//! Kasuari linear layout solver and exact QuickXplain MUS conflict attribution.
//!
//! Solves 2D node bounding boxes `(left, right, top, bottom)` from linear layout
//! constraints using `kasuari`, extracts exact Minimal Unsatisfiable Subsets (MUS)
//! via prefix shrinking and QuickXplain when hard constraints conflict, and applies
//! deterministic soft preferences for auto-sizing, container shrink-wrap, and
//! overlap-free staggering.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::error::Error;
use std::fmt;

use kasuari::{
    AddConstraintError, Constraint, Expression, RelationalOperator, RemoveConstraintError, Solver,
    Strength, Term, Variable,
};
use sculta_core::lint::Rect2D;
use sculta_scene2d::SourceProvenance;
use serde::{Deserialize, Serialize};

/// Minimum positive extent enforced on fixed-dimension axes in base axioms.
const MIN_FIXED_EXTENT: f64 = 1e-3;

/// Maximum finite coordinate or dimension magnitude accepted by the layout solver.
const MAX_COORD_MAGNITUDE: f64 = 1e9;

/// Maximum permitted post-normalization residual on hard linear bounds.
const HARD_BOUND_TOLERANCE: f64 = 1e-3;

/// Default canvas width returned when solving an empty node list without `canvas_w`.
const EMPTY_CANVAS_W: f64 = 320.0;

/// Default canvas height returned when solving an empty node list without `canvas_h`.
const EMPTY_CANVAS_H: f64 = 180.0;

/// Dyadic denominator (`2^16`) giving exact IEEE-754 `f64` strength steps of
/// `2^-16 = 1.52587890625e-5` (1,525x above `kasuari`'s `near_zero = 1e-8`) with zero
/// rounding drift in linear objective combinations.
const DYADIC_SCALE: f64 = 65_536.0;

/// Exact dyadic strength units (`units / 2^16`) for every soft tier.
const UNITS_LEAF_AUTOFIT: u64 = 1024 * 65_536;
const UNITS_REPAIR_STRONG: u64 = 896 * 65_536;
const UNITS_PREFERRED_GAP: u64 = 768 * 65_536;
const UNITS_REPAIR_SOFT: u64 = 640 * 65_536;
const UNITS_BBOX_BOUND: u64 = 512 * 65_536;
const UNITS_SEED_SEP: u64 = 352 * 65_536;
const UNITS_STAGGER_MIN: u64 = 200 * 65_536;
const UNITS_SEED_EXACT: u64 = 128 * 65_536;
const UNITS_REPAIR_EXACT: u64 = 80 * 65_536;
const UNITS_SEED_ALIGN: u64 = 64 * 65_536;
const UNITS_STAGGER_EXACT: u64 = 48 * 65_536;
const UNITS_PERP_ALIGN: u64 = 20 * 65_536;
const UNITS_CONTAINER_SHRINK: u64 = 4 * 65_536;
const UNITS_BBOX_TIGHT: u64 = 2 * 65_536;
const UNITS_PARENT_PIN: u64 = 65_536;
const UNITS_ORIGIN_ANCHOR: u64 = 32_768;
const UNITS_FALLBACK_GRAVITY: u64 = 512; // 2^-7 = 0.0078125

/// Soft constraint strength tiers (strictly below `Strength::REQUIRED`, exact dyadic
/// multiples of `2^-16` to avoid `~1e-8` cancellation residuals in `kasuari::Solver::optimize`).
const STRENGTH_LEAF_AUTOFIT: Strength = Strength::new(1024.0);
const STRENGTH_REPAIR_STRONG: Strength = Strength::new(896.0);
const STRENGTH_PREFERRED_GAP: Strength = Strength::new(768.0);
const STRENGTH_REPAIR_SOFT: Strength = Strength::new(640.0);
const STRENGTH_BBOX_BOUND: Strength = Strength::new(512.0);
const STRENGTH_SEED_SEP: Strength = Strength::new(352.0);
const STRENGTH_STAGGER_MIN: Strength = Strength::new(200.0);
const STRENGTH_SEED_EXACT: Strength = Strength::new(128.0);
const STRENGTH_REPAIR_EXACT: Strength = Strength::new(80.0);
const STRENGTH_SEED_ALIGN: Strength = Strength::new(64.0);
const STRENGTH_STAGGER_EXACT: Strength = Strength::new(48.0);
const STRENGTH_PERP_ALIGN: Strength = Strength::new(20.0);
const STRENGTH_CONTAINER_SHRINK: Strength = Strength::new(4.0);
const STRENGTH_BBOX_TIGHT: Strength = Strength::new(2.0);
const STRENGTH_PARENT_PIN: Strength = Strength::new(1.0);
const STRENGTH_ORIGIN_ANCHOR: Strength = Strength::new(0.5);
const STRENGTH_FALLBACK_GRAVITY: Strength = Strength::new(0.0078125);

/// Returns deterministic `(max_initial_overlaps, max_iters, max_trials)` budgets for
/// Layer 2 incremental repair, scaled by solid node count so dense 25–40+ node graphs avoid
/// expensive multi-round `remove_constraint` cascades and fall back promptly to Layer 3a/3b.
const fn layer2_repair_budget(n_solid_nodes: usize) -> (usize, usize, usize) {
    if n_solid_nodes <= 16 {
        (12, 16, 64)
    } else if n_solid_nodes <= 24 {
        (8, 10, 32)
    } else {
        (4, 4, 12)
    }
}

fn base_tier_units(strength: Strength) -> Option<u64> {
    if strength == STRENGTH_LEAF_AUTOFIT {
        Some(UNITS_LEAF_AUTOFIT)
    } else if strength == STRENGTH_REPAIR_STRONG {
        Some(UNITS_REPAIR_STRONG)
    } else if strength == STRENGTH_PREFERRED_GAP {
        Some(UNITS_PREFERRED_GAP)
    } else if strength == STRENGTH_REPAIR_SOFT {
        Some(UNITS_REPAIR_SOFT)
    } else if strength == STRENGTH_BBOX_BOUND {
        Some(UNITS_BBOX_BOUND)
    } else if strength == STRENGTH_SEED_SEP {
        Some(UNITS_SEED_SEP)
    } else if strength == STRENGTH_STAGGER_MIN {
        Some(UNITS_STAGGER_MIN)
    } else if strength == STRENGTH_SEED_EXACT {
        Some(UNITS_SEED_EXACT)
    } else if strength == STRENGTH_REPAIR_EXACT {
        Some(UNITS_REPAIR_EXACT)
    } else if strength == STRENGTH_SEED_ALIGN {
        Some(UNITS_SEED_ALIGN)
    } else if strength == STRENGTH_STAGGER_EXACT {
        Some(UNITS_STAGGER_EXACT)
    } else if strength == STRENGTH_PERP_ALIGN {
        Some(UNITS_PERP_ALIGN)
    } else if strength == STRENGTH_CONTAINER_SHRINK {
        Some(UNITS_CONTAINER_SHRINK)
    } else if strength == STRENGTH_BBOX_TIGHT {
        Some(UNITS_BBOX_TIGHT)
    } else if strength == STRENGTH_PARENT_PIN {
        Some(UNITS_PARENT_PIN)
    } else if strength == STRENGTH_ORIGIN_ANCHOR {
        Some(UNITS_ORIGIN_ANCHOR)
    } else if strength == STRENGTH_FALLBACK_GRAVITY {
        Some(UNITS_FALLBACK_GRAVITY)
    } else {
        None
    }
}

fn strength_from_units(units: u64) -> Strength {
    Strength::new((units as f64) / DYADIC_SCALE)
}

/// Applies an exact dyadic (`units / 2^16`) per-tier tie-breaking perturbation with zero
/// binary-float rounding error against `kasuari`'s `near_zero = 1e-8`, preserving strict
/// separation between every pair of priority tiers.
fn perturb_dyadic(base_units: u64, tier_seq: usize) -> Strength {
    let drop = if base_units <= UNITS_FALLBACK_GRAVITY {
        (tier_seq as u64).min(base_units / 2)
    } else {
        let band = (base_units / 64).max(1);
        let k = tier_seq as f64;
        let raw = ((band as f64) * (k / (k + 256.0))).round() as u64;
        raw.max((tier_seq as u64).min(band)).min(band)
    };
    strength_from_units(base_units - drop)
}

/// Side along which two nodes touch flush with zero gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlushSide {
    /// Subject's left edge equals target's right edge.
    #[default]
    East,
    /// Subject's right edge equals target's left edge.
    West,
    /// Subject's bottom edge equals target's top edge.
    North,
    /// Subject's top edge equals target's bottom edge.
    South,
}

/// Dimension axis along which an explicit fixed dimension under-sizes a node's minimum bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverflowAxis {
    /// Horizontal width axis.
    Width,
    /// Vertical height axis.
    Height,
}

/// Solver input specification for a single 2D node or container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverNodeSpec {
    /// Unique semantic node identifier.
    pub id: String,
    /// Whether this node acts as a shrink-wrapping container (`zone` / `group`).
    pub is_container: bool,
    /// Minimum measured width (strictly positive).
    pub min_w: f64,
    /// Minimum measured height (strictly positive).
    pub min_h: f64,
    /// Vertical header reserve inside a container (`>= 0.0`).
    pub header_reserve: f64,
    /// Optional explicit fixed width (strictly positive when present).
    pub fixed_w: Option<f64>,
    /// Optional explicit fixed height (strictly positive when present).
    pub fixed_h: Option<f64>,
    /// Internal padding applied to lexical children (`>= 0.0`).
    pub pad: f64,
    /// Optional lexical parent container identifier.
    pub parent_id: Option<String>,
    /// Source provenance of the node declaration.
    pub provenance: SourceProvenance,
}

/// Linear layout constraint kind relating a subject node to a target node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConstraintKind {
    /// `node.left >= target.right + gap` (or `node.left == target.right` if `flush`).
    EastOf {
        target: String,
        gap: f64,
        flush: bool,
    },
    /// `target.left >= node.right + gap` (or `node.right == target.left` if `flush`).
    WestOf {
        target: String,
        gap: f64,
        flush: bool,
    },
    /// `target.top >= node.bottom + gap` (or `node.bottom == target.top` if `flush`).
    NorthOf {
        target: String,
        gap: f64,
        flush: bool,
    },
    /// `node.top >= target.bottom + gap` (or `node.top == target.bottom` if `flush`).
    SouthOf {
        target: String,
        gap: f64,
        flush: bool,
    },
    /// Horizontal center alignment: `node.left + node.right == target.left + target.right`.
    AlignX { target: String },
    /// Vertical center alignment: `node.top + node.bottom == target.top + target.bottom`.
    AlignY { target: String },
    /// Left edge alignment: `node.left == target.left`.
    AlignLeft { target: String },
    /// Right edge alignment: `node.right == target.right`.
    AlignRight { target: String },
    /// Top edge alignment: `node.top == target.top`.
    AlignTop { target: String },
    /// Bottom edge alignment: `node.bottom == target.bottom`.
    AlignBottom { target: String },
    /// Zero-gap flush contact along the specified side of `target`.
    Flush { target: String, side: FlushSide },
    /// Containment inside `target` respecting `target.header_reserve` and `pad`.
    Inside { target: String, pad: f64 },
}

/// Tagged user layout constraint attached to a subject node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverConstraint {
    /// Subject node identifier.
    pub node_id: String,
    /// Constraint relation and parameters.
    pub kind: ConstraintKind,
    /// Human- and agent-readable description of this constraint.
    pub description: String,
    /// Source provenance for conflict attribution.
    pub provenance: SourceProvenance,
}

/// Complete input problem passed to [`solve_layout`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverInput {
    /// Ordered node declarations.
    pub nodes: Vec<SolverNodeSpec>,
    /// Ordered explicit layout constraints.
    pub constraints: Vec<SolverConstraint>,
    /// Optional explicit output canvas width.
    pub canvas_w: Option<f64>,
    /// Optional explicit output canvas height.
    pub canvas_h: Option<f64>,
    /// Outer padding applied during origin normalization (`>= 0.0`).
    pub canvas_pad: f64,
    /// Default separation gap used for soft staggering (`>= 0.0`).
    pub default_gap: f64,
}

/// Non-fatal overflow hint emitted when an explicit fixed size is smaller than measured minimum bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverflowHint {
    /// Node identifier whose fixed extent is smaller than its measured minimum.
    pub node_id: String,
    /// Axis along which overflow occurs.
    pub axis: OverflowAxis,
    /// User-specified fixed dimension.
    pub fixed: f64,
    /// Measured minimum dimension required by content.
    pub required_min: f64,
    /// Source provenance of the node declaration.
    pub provenance: SourceProvenance,
}

/// Solved deterministic 2D bounding-box layout and canvas dimensions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolvedLayout {
    /// Solved normalized axis-aligned bounding boxes keyed by node ID.
    pub rects: BTreeMap<String, Rect2D>,
    /// Output canvas width.
    pub width: f64,
    /// Output canvas height.
    pub height: f64,
    /// Overflow hints for nodes whose explicit fixed dimensions are smaller than `min_w`/`min_h`.
    pub overflows: Vec<OverflowHint>,
}

/// Single irreducible conflicting statement from QuickXplain MUS extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictStatement {
    /// Node identifier associated with the conflicting statement.
    pub target_id: String,
    /// Human-readable description of the conflicting constraint.
    pub description: String,
    /// Source provenance identifying the conflicting line/span.
    pub provenance: SourceProvenance,
}

/// Error returned by [`solve_layout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolverError {
    /// Malformed solver input (duplicate/empty/unknown IDs, self-reference, invalid numbers).
    InvalidInput(String),
    /// Hard constraints are unsatisfiable; `conflicts` contains an exact Minimal Unsatisfiable Subset.
    Overconstrained {
        /// Deterministically sorted irreducible conflict statements.
        conflicts: Vec<ConflictStatement>,
    },
    /// Unexpected internal solver failure or post-normalization hard-bound violation.
    Internal(String),
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid layout input: {msg}"),
            Self::Overconstrained { conflicts } => {
                write!(
                    f,
                    "overconstrained layout ({} irreducible conflicting statement(s)):",
                    conflicts.len()
                )?;
                for conflict in conflicts {
                    write!(
                        f,
                        " [line {} `{}`: {}]",
                        conflict.provenance.span.line, conflict.target_id, conflict.description
                    )?;
                }
                Ok(())
            }
            Self::Internal(msg) => write!(f, "internal layout solver error: {msg}"),
        }
    }
}

impl Error for SolverError {}

/// Axis variable selector for a single node's bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum VarAxis {
    Left,
    Right,
    Top,
    Bottom,
}

impl VarAxis {
    const fn index(self) -> usize {
        match self {
            Self::Left => 0,
            Self::Right => 1,
            Self::Top => 2,
            Self::Bottom => 3,
        }
    }
}

/// Variable reference inside a pure-data [`LinearRule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum VarRef {
    Node(usize, VarAxis),
    Aux(usize),
}

/// Pure-data linear term `coeff * var`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct LinearTerm {
    var: VarRef,
    coeff: f64,
}

/// Relational operator for a pure-data [`LinearRule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RuleOp {
    Eq,
    Le,
    Ge,
}

/// Canonicalized linear term key used for deterministic structural deduplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalTerm {
    var: VarRef,
    coeff_bits: u64,
}

/// Canonicalized hard linear rule key used for deterministic structural deduplication.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalRule {
    op: RuleOp,
    rhs_bits: u64,
    terms: Vec<CanonicalTerm>,
}

/// Directional side relative to an anchor node for canonical peer bucketing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PeerSide {
    East,
    West,
    North,
    South,
}

impl PeerSide {
    const fn opposite(self) -> Self {
        match self {
            Self::East => Self::West,
            Self::West => Self::East,
            Self::North => Self::South,
            Self::South => Self::North,
        }
    }

    const fn is_horizontal(self) -> bool {
        matches!(self, Self::East | Self::West)
    }
}

fn ordered_pair(a: usize, b: usize) -> (usize, usize) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Pure-data linear rule representing `sum(coeff_k * var_k) op rhs` at `strength`.
#[derive(Debug, Clone)]
struct LinearRule {
    terms: Vec<LinearTerm>,
    op: RuleOp,
    rhs: f64,
    strength: Strength,
}

impl LinearRule {
    fn new(terms: Vec<LinearTerm>, op: RuleOp, rhs: f64, strength: Strength) -> Self {
        Self {
            terms,
            op,
            rhs,
            strength,
        }
    }

    fn diff(a: VarRef, b: VarRef, op: RuleOp, rhs: f64, strength: Strength) -> Self {
        Self::new(
            vec![
                LinearTerm { var: a, coeff: 1.0 },
                LinearTerm {
                    var: b,
                    coeff: -1.0,
                },
            ],
            op,
            rhs,
            strength,
        )
    }

    fn single(var: VarRef, op: RuleOp, rhs: f64, strength: Strength) -> Self {
        Self::new(vec![LinearTerm { var, coeff: 1.0 }], op, rhs, strength)
    }

    fn to_kasuari(&self, node_vars: &[[Variable; 4]], aux_vars: &[Variable]) -> Constraint {
        let terms: Vec<Term> = self
            .terms
            .iter()
            .map(|t| {
                let variable = match t.var {
                    VarRef::Node(idx, axis) => node_vars[idx][axis.index()],
                    VarRef::Aux(idx) => aux_vars[idx],
                };
                Term::new(variable, t.coeff)
            })
            .collect();
        let expr = Expression::new(terms, -self.rhs);
        let op = match self.op {
            RuleOp::Eq => RelationalOperator::Equal,
            RuleOp::Le => RelationalOperator::LessOrEqual,
            RuleOp::Ge => RelationalOperator::GreaterOrEqual,
        };
        Constraint::new(expr, op, self.strength)
    }
}

/// Tagged bundle of `REQUIRED` rules treated as a single atomic unit during MUS extraction.
#[derive(Debug, Clone)]
struct TaggedGroup {
    target_id: String,
    description: String,
    provenance: SourceProvenance,
    rules: Vec<LinearRule>,
}

/// Result of a pure hard-constraint satisfiability trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HardSat {
    Sat,
    Unsat,
}

/// Disjoint-set union structure for grouping siblings into constraint-connected components.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let gp = self.parent[self.parent[x]];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Primary rank progression direction for a [`SoftLayoutSeed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftSeedDir {
    /// Left-to-right ranks (primary axis = X, perpendicular axis = Y).
    Lr,
    /// Top-to-bottom ranks (primary axis = Y, perpendicular axis = X).
    Tb,
}

/// Per-scope Sugiyama `(rank, order_in_rank)` map keyed by node identifier.
pub type SeedScopeLayers = BTreeMap<String, (usize, usize)>;

/// Soft hierarchical rank/order seeding hints injected strictly below hard constraints
/// and preferred explicit gaps.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftLayoutSeed {
    /// Primary rank progression direction.
    pub dir: SoftSeedDir,
    /// Desired separation gap between adjacent ranks (`>= 0.0`).
    pub rank_gap: f64,
    /// Desired separation gap between consecutive nodes within a rank (`>= 0.0`).
    pub node_gap: f64,
    /// Per-scope `(scope_parent_id, node_id -> (rank, order_in_rank))` assignments.
    pub scopes: Vec<(Option<String>, SeedScopeLayers)>,
}

/// Solves a 2D linear layout problem and returns normalized rectangles or an exact MUS error.
pub fn solve_layout(input: &SolverInput) -> Result<SolvedLayout, SolverError> {
    solve_layout_with_seed(input, None)
}

/// Solves a 2D linear layout problem with optional soft layered seeding hints.
///
/// Hard constraints (`Strength::REQUIRED`) and QuickXplain MUS extraction never inspect `seed`,
/// so soft seeding can never trigger spurious `OVERCONSTRAINED` errors.
pub fn solve_layout_with_seed(
    input: &SolverInput,
    seed: Option<&SoftLayoutSeed>,
) -> Result<SolvedLayout, SolverError> {
    let id_to_idx = validate_input(input)?;
    if let Some(s) = seed {
        validate_non_negative(s.rank_gap, "seed.rank_gap")?;
        validate_non_negative(s.node_gap, "seed.node_gap")?;
    }

    if input.nodes.is_empty() {
        return Ok(SolvedLayout {
            rects: BTreeMap::new(),
            width: input.canvas_w.unwrap_or(EMPTY_CANVAS_W),
            height: input.canvas_h.unwrap_or(EMPTY_CANVAS_H),
            overflows: Vec::new(),
        });
    }

    let n_nodes = input.nodes.len();
    let mut base_rules: Vec<LinearRule> = Vec::with_capacity(n_nodes * 2);
    let mut overflows: Vec<OverflowHint> = Vec::new();
    let mut groups: Vec<TaggedGroup> = Vec::new();

    // 1. Base axioms (never dropped during MUS) + fixed dimension tagged groups.
    for (idx, node) in input.nodes.iter().enumerate() {
        if let Some(fw) = node.fixed_w {
            base_rules.push(LinearRule::diff(
                VarRef::Node(idx, VarAxis::Right),
                VarRef::Node(idx, VarAxis::Left),
                RuleOp::Ge,
                MIN_FIXED_EXTENT,
                Strength::REQUIRED,
            ));
            if fw < node.min_w {
                overflows.push(OverflowHint {
                    node_id: node.id.clone(),
                    axis: OverflowAxis::Width,
                    fixed: fw,
                    required_min: node.min_w,
                    provenance: node.provenance.clone(),
                });
            }
            groups.push(TaggedGroup {
                target_id: node.id.clone(),
                description: format!("fixed width of '{}' = {fw}", node.id),
                provenance: node.provenance.clone(),
                rules: vec![LinearRule::diff(
                    VarRef::Node(idx, VarAxis::Right),
                    VarRef::Node(idx, VarAxis::Left),
                    RuleOp::Eq,
                    fw,
                    Strength::REQUIRED,
                )],
            });
        } else {
            base_rules.push(LinearRule::diff(
                VarRef::Node(idx, VarAxis::Right),
                VarRef::Node(idx, VarAxis::Left),
                RuleOp::Ge,
                node.min_w,
                Strength::REQUIRED,
            ));
        }

        if let Some(fh) = node.fixed_h {
            base_rules.push(LinearRule::diff(
                VarRef::Node(idx, VarAxis::Bottom),
                VarRef::Node(idx, VarAxis::Top),
                RuleOp::Ge,
                MIN_FIXED_EXTENT,
                Strength::REQUIRED,
            ));
            if fh < node.min_h {
                overflows.push(OverflowHint {
                    node_id: node.id.clone(),
                    axis: OverflowAxis::Height,
                    fixed: fh,
                    required_min: node.min_h,
                    provenance: node.provenance.clone(),
                });
            }
            groups.push(TaggedGroup {
                target_id: node.id.clone(),
                description: format!("fixed height of '{}' = {fh}", node.id),
                provenance: node.provenance.clone(),
                rules: vec![LinearRule::diff(
                    VarRef::Node(idx, VarAxis::Bottom),
                    VarRef::Node(idx, VarAxis::Top),
                    RuleOp::Eq,
                    fh,
                    Strength::REQUIRED,
                )],
            });
        } else {
            base_rules.push(LinearRule::diff(
                VarRef::Node(idx, VarAxis::Bottom),
                VarRef::Node(idx, VarAxis::Top),
                RuleOp::Ge,
                node.min_h,
                Strength::REQUIRED,
            ));
        }
    }

    // Track explicit `Inside` pairs so lexical `parent_id` containment does not duplicate them.
    let mut explicit_inside_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut effective_parent: Vec<Option<usize>> = vec![None; n_nodes];
    let mut effective_parent_pad: Vec<f64> = vec![0.0; n_nodes];

    for constraint in &input.constraints {
        if let ConstraintKind::Inside { target, pad } = &constraint.kind {
            let child_idx = id_to_idx[&constraint.node_id];
            let parent_idx = id_to_idx[target];
            explicit_inside_pairs.insert((child_idx, parent_idx));
            if effective_parent[child_idx].is_none() {
                effective_parent[child_idx] = Some(parent_idx);
                effective_parent_pad[child_idx] = *pad;
            }
        }
    }

    // 2. Lexical `parent_id` containment groups.
    for (child_idx, node) in input.nodes.iter().enumerate() {
        if let Some(parent_id) = &node.parent_id {
            let parent_idx = id_to_idx[parent_id];
            let parent_node = &input.nodes[parent_idx];
            if effective_parent[child_idx].is_none() {
                effective_parent[child_idx] = Some(parent_idx);
                effective_parent_pad[child_idx] = parent_node.pad;
            }
            if explicit_inside_pairs.contains(&(child_idx, parent_idx)) {
                continue;
            }
            groups.push(TaggedGroup {
                target_id: node.id.clone(),
                description: format!(
                    "containment of '{}' inside '{parent_id}' (pad={})",
                    node.id, parent_node.pad
                ),
                provenance: node.provenance.clone(),
                rules: build_inside_rules(
                    child_idx,
                    parent_idx,
                    parent_node.pad,
                    parent_node.header_reserve,
                ),
            });
        }
    }

    // 3. Explicit user constraint groups.
    for constraint in &input.constraints {
        let node_idx = id_to_idx[&constraint.node_id];
        let description = if constraint.description.trim().is_empty()
            || constraint.description.contains('\n')
            || constraint.description.contains('\r')
        {
            fallback_constraint_description(&constraint.node_id, &constraint.kind)
        } else {
            constraint.description.clone()
        };
        let rules = build_user_hard_rules(input, &id_to_idx, node_idx, &constraint.kind);
        groups.push(TaggedGroup {
            target_id: constraint.node_id.clone(),
            description,
            provenance: constraint.provenance.clone(),
            rules,
        });
    }

    // 4. Hard satisfiability check by independent variable component; extract exact MUS on UNSAT.
    let all_indices: Vec<usize> = (0..groups.len()).collect();
    let hard_components = partition_hard_components(n_nodes, &groups, &all_indices);
    for comp in &hard_components {
        if check_hard_sat(n_nodes, &base_rules, &groups, comp)? == HardSat::Unsat {
            let conflicts = extract_mus(n_nodes, &base_rules, &groups, comp)?;
            return Err(SolverError::Overconstrained { conflicts });
        }
    }

    // 5. Build deterministic soft preferences now that the hard system is proven SAT.
    let (soft_rules, aux_count) = build_soft_rules(
        input,
        &id_to_idx,
        &effective_parent,
        &effective_parent_pad,
        seed,
    );

    // 6. Final full solve in a single reusable kasuari::Solver.
    let (mut solver, node_vars, aux_vars) =
        build_solved_system(n_nodes, &base_rules, &groups, &soft_rules, aux_count)?;
    let mut raw_rects = read_raw_rects(&solver, &node_vars);

    // 6b. Bounded incremental surgical repair + scope-selective/manual fallback if soft
    // seeding still left sibling overlaps (preserves hard SAT/MUS isolation above).
    if let Some(layout_seed) = seed
        && !find_sibling_overlaps(&raw_rects, &effective_parent).is_empty()
    {
        raw_rects = repair_or_fallback_seeded_layout(
            input,
            &id_to_idx,
            &effective_parent,
            &effective_parent_pad,
            &base_rules,
            &groups,
            &mut solver,
            &node_vars,
            &aux_vars,
            layout_seed,
            raw_rects,
        )?;
    }

    // 7. Validate finiteness/bounds across final raw rectangles and normalize origin.
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (idx, node) in input.nodes.iter().enumerate() {
        let [l, t, r, b] = raw_rects[idx];
        if !l.is_finite() || !r.is_finite() || !t.is_finite() || !b.is_finite() {
            return Err(SolverError::Internal(format!(
                "solver produced non-finite coordinates for node `{}`",
                node.id
            )));
        }
        if r < l - 1e-6 || b < t - 1e-6 {
            return Err(SolverError::Internal(format!(
                "solver produced inverted bounds for node `{}`: [{l}, {t}, {r}, {b}]",
                node.id
            )));
        }
        min_x = min_x.min(l);
        min_y = min_y.min(t);
        max_x = max_x.max(r);
        max_y = max_y.max(b);
    }

    let shift_x = input.canvas_pad - min_x;
    let shift_y = input.canvas_pad - min_y;
    let mut rects = BTreeMap::new();
    let mut norm_vars: Vec<[f64; 4]> = Vec::with_capacity(n_nodes);
    for (idx, node) in input.nodes.iter().enumerate() {
        let [l, t, r, b] = raw_rects[idx];
        let x0 = clean_zero(l + shift_x);
        let y0 = clean_zero(t + shift_y);
        let x1 = clean_zero(r + shift_x);
        let y1 = clean_zero(b + shift_y);
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(SolverError::Internal(format!(
                "normalized coordinates overflowed for node `{}`",
                node.id
            )));
        }
        let final_w = x1 - x0;
        let final_h = y1 - y0;
        if let Some(fw) = node.fixed_w {
            if (final_w - fw).abs() > HARD_BOUND_TOLERANCE {
                return Err(SolverError::Internal(format!(
                    "post-normalization fixed width drift for node `{}`: expected {fw}, got {final_w}",
                    node.id
                )));
            }
        } else if final_w < node.min_w - HARD_BOUND_TOLERANCE {
            return Err(SolverError::Internal(format!(
                "post-normalization width below minimum for node `{}`: min {}, got {final_w}",
                node.id, node.min_w
            )));
        }
        if let Some(fh) = node.fixed_h {
            if (final_h - fh).abs() > HARD_BOUND_TOLERANCE {
                return Err(SolverError::Internal(format!(
                    "post-normalization fixed height drift for node `{}`: expected {fh}, got {final_h}",
                    node.id
                )));
            }
        } else if final_h < node.min_h - HARD_BOUND_TOLERANCE {
            return Err(SolverError::Internal(format!(
                "post-normalization height below minimum for node `{}`: min {}, got {final_h}",
                node.id, node.min_h
            )));
        }
        norm_vars.push([x0, x1, y0, y1]);
        rects.insert(node.id.clone(), Rect2D::new(x0, y0, x1, y1));
    }

    for rule in &base_rules {
        verify_hard_rule(rule, &norm_vars)?;
    }
    for group in &groups {
        for rule in &group.rules {
            verify_hard_rule(rule, &norm_vars)?;
        }
    }

    let content_w = (max_x - min_x).max(0.0);
    let content_h = (max_y - min_y).max(0.0);
    let width = clean_zero(input.canvas_w.unwrap_or(content_w + 2.0 * input.canvas_pad));
    let height = clean_zero(input.canvas_h.unwrap_or(content_h + 2.0 * input.canvas_pad));
    if !width.is_finite() || !height.is_finite() {
        return Err(SolverError::Internal(String::from(
            "computed canvas dimensions are non-finite",
        )));
    }

    Ok(SolvedLayout {
        rects,
        width,
        height,
        overflows,
    })
}

fn clean_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn verify_hard_rule(rule: &LinearRule, norm_vars: &[[f64; 4]]) -> Result<(), SolverError> {
    let mut lhs = 0.0_f64;
    for term in &rule.terms {
        let val = match term.var {
            VarRef::Node(idx, axis) => norm_vars[idx][axis.index()],
            VarRef::Aux(_) => {
                return Err(SolverError::Internal(String::from(
                    "unexpected auxiliary variable in hard rule verification",
                )));
            }
        };
        lhs += term.coeff * val;
    }
    if !lhs.is_finite() {
        return Err(SolverError::Internal(String::from(
            "hard rule evaluation produced non-finite value after normalization",
        )));
    }
    let satisfied = match rule.op {
        RuleOp::Eq => (lhs - rule.rhs).abs() <= HARD_BOUND_TOLERANCE,
        RuleOp::Le => lhs <= rule.rhs + HARD_BOUND_TOLERANCE,
        RuleOp::Ge => lhs >= rule.rhs - HARD_BOUND_TOLERANCE,
    };
    if !satisfied {
        return Err(SolverError::Internal(format!(
            "post-normalization hard constraint drift exceeded tolerance {HARD_BOUND_TOLERANCE}: lhs={lhs}, op={:?}, rhs={}",
            rule.op, rule.rhs
        )));
    }
    Ok(())
}

fn validate_positive(val: f64, field: &str) -> Result<(), SolverError> {
    if !val.is_finite() || !(MIN_FIXED_EXTENT..=MAX_COORD_MAGNITUDE).contains(&val) {
        return Err(SolverError::InvalidInput(format!(
            "{field} must be finite and within [{MIN_FIXED_EXTENT}, {MAX_COORD_MAGNITUDE}] (got {val})"
        )));
    }
    Ok(())
}

fn validate_non_negative(val: f64, field: &str) -> Result<(), SolverError> {
    if !val.is_finite() || !(0.0..=MAX_COORD_MAGNITUDE).contains(&val) {
        return Err(SolverError::InvalidInput(format!(
            "{field} must be finite and within [0, {MAX_COORD_MAGNITUDE}] (got {val})"
        )));
    }
    Ok(())
}

fn constraint_target(kind: &ConstraintKind) -> &str {
    match kind {
        ConstraintKind::EastOf { target, .. }
        | ConstraintKind::WestOf { target, .. }
        | ConstraintKind::NorthOf { target, .. }
        | ConstraintKind::SouthOf { target, .. }
        | ConstraintKind::AlignX { target }
        | ConstraintKind::AlignY { target }
        | ConstraintKind::AlignLeft { target }
        | ConstraintKind::AlignRight { target }
        | ConstraintKind::AlignTop { target }
        | ConstraintKind::AlignBottom { target }
        | ConstraintKind::Flush { target, .. }
        | ConstraintKind::Inside { target, .. } => target.as_str(),
    }
}

fn validate_input(input: &SolverInput) -> Result<BTreeMap<String, usize>, SolverError> {
    validate_non_negative(input.canvas_pad, "canvas_pad")?;
    validate_non_negative(input.default_gap, "default_gap")?;
    if let Some(cw) = input.canvas_w {
        validate_positive(cw, "canvas_w")?;
    }
    if let Some(ch) = input.canvas_h {
        validate_positive(ch, "canvas_h")?;
    }

    let mut id_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, node) in input.nodes.iter().enumerate() {
        if node.id.is_empty() {
            return Err(SolverError::InvalidInput(format!(
                "node at index {idx} has an empty id"
            )));
        }
        if id_to_idx.insert(node.id.clone(), idx).is_some() {
            return Err(SolverError::InvalidInput(format!(
                "duplicate node id `{}`",
                node.id
            )));
        }
        validate_positive(node.min_w, &format!("node `{}`.min_w", node.id))?;
        validate_positive(node.min_h, &format!("node `{}`.min_h", node.id))?;
        validate_non_negative(
            node.header_reserve,
            &format!("node `{}`.header_reserve", node.id),
        )?;
        validate_non_negative(node.pad, &format!("node `{}`.pad", node.id))?;
        if let Some(fw) = node.fixed_w {
            validate_positive(fw, &format!("node `{}`.fixed_w", node.id))?;
        }
        if let Some(fh) = node.fixed_h {
            validate_positive(fh, &format!("node `{}`.fixed_h", node.id))?;
        }
    }

    for node in &input.nodes {
        if let Some(parent_id) = &node.parent_id {
            if parent_id == &node.id {
                return Err(SolverError::InvalidInput(format!(
                    "node `{}` cannot be its own parent",
                    node.id
                )));
            }
            if !id_to_idx.contains_key(parent_id) {
                return Err(SolverError::InvalidInput(format!(
                    "node `{}` references unknown parent_id `{parent_id}`",
                    node.id
                )));
            }
        }
    }

    for (idx, constraint) in input.constraints.iter().enumerate() {
        if !id_to_idx.contains_key(&constraint.node_id) {
            return Err(SolverError::InvalidInput(format!(
                "constraint {idx} references unknown node_id `{}`",
                constraint.node_id
            )));
        }
        let target = constraint_target(&constraint.kind);
        if !id_to_idx.contains_key(target) {
            return Err(SolverError::InvalidInput(format!(
                "constraint {idx} on `{}` references unknown target `{target}`",
                constraint.node_id
            )));
        }
        if constraint.node_id == target {
            return Err(SolverError::InvalidInput(format!(
                "constraint {idx} on `{}` cannot target itself",
                constraint.node_id
            )));
        }
        match &constraint.kind {
            ConstraintKind::EastOf { gap, .. }
            | ConstraintKind::WestOf { gap, .. }
            | ConstraintKind::NorthOf { gap, .. }
            | ConstraintKind::SouthOf { gap, .. } => {
                validate_non_negative(*gap, &format!("constraint {idx} gap"))?;
            }
            ConstraintKind::Inside { pad, .. } => {
                validate_non_negative(*pad, &format!("constraint {idx} pad"))?;
            }
            ConstraintKind::AlignX { .. }
            | ConstraintKind::AlignY { .. }
            | ConstraintKind::AlignLeft { .. }
            | ConstraintKind::AlignRight { .. }
            | ConstraintKind::AlignTop { .. }
            | ConstraintKind::AlignBottom { .. }
            | ConstraintKind::Flush { .. } => {}
        }
    }

    Ok(id_to_idx)
}

fn build_inside_rules(
    child_idx: usize,
    parent_idx: usize,
    pad: f64,
    header_reserve: f64,
) -> Vec<LinearRule> {
    vec![
        // child.left >= parent.left + pad
        LinearRule::diff(
            VarRef::Node(child_idx, VarAxis::Left),
            VarRef::Node(parent_idx, VarAxis::Left),
            RuleOp::Ge,
            pad,
            Strength::REQUIRED,
        ),
        // child.right <= parent.right - pad
        LinearRule::diff(
            VarRef::Node(child_idx, VarAxis::Right),
            VarRef::Node(parent_idx, VarAxis::Right),
            RuleOp::Le,
            -pad,
            Strength::REQUIRED,
        ),
        // child.top >= parent.top + header_reserve + pad
        LinearRule::diff(
            VarRef::Node(child_idx, VarAxis::Top),
            VarRef::Node(parent_idx, VarAxis::Top),
            RuleOp::Ge,
            header_reserve + pad,
            Strength::REQUIRED,
        ),
        // child.bottom <= parent.bottom - pad
        LinearRule::diff(
            VarRef::Node(child_idx, VarAxis::Bottom),
            VarRef::Node(parent_idx, VarAxis::Bottom),
            RuleOp::Le,
            -pad,
            Strength::REQUIRED,
        ),
    ]
}

fn build_user_hard_rules(
    input: &SolverInput,
    id_to_idx: &BTreeMap<String, usize>,
    node_idx: usize,
    kind: &ConstraintKind,
) -> Vec<LinearRule> {
    let target_idx = id_to_idx[constraint_target(kind)];
    match kind {
        ConstraintKind::EastOf { gap, flush, .. } => {
            if *flush {
                vec![LinearRule::diff(
                    VarRef::Node(node_idx, VarAxis::Left),
                    VarRef::Node(target_idx, VarAxis::Right),
                    RuleOp::Eq,
                    0.0,
                    Strength::REQUIRED,
                )]
            } else {
                vec![LinearRule::diff(
                    VarRef::Node(node_idx, VarAxis::Left),
                    VarRef::Node(target_idx, VarAxis::Right),
                    RuleOp::Ge,
                    *gap,
                    Strength::REQUIRED,
                )]
            }
        }
        ConstraintKind::WestOf { gap, flush, .. } => {
            if *flush {
                vec![LinearRule::diff(
                    VarRef::Node(node_idx, VarAxis::Right),
                    VarRef::Node(target_idx, VarAxis::Left),
                    RuleOp::Eq,
                    0.0,
                    Strength::REQUIRED,
                )]
            } else {
                vec![LinearRule::diff(
                    VarRef::Node(target_idx, VarAxis::Left),
                    VarRef::Node(node_idx, VarAxis::Right),
                    RuleOp::Ge,
                    *gap,
                    Strength::REQUIRED,
                )]
            }
        }
        ConstraintKind::NorthOf { gap, flush, .. } => {
            if *flush {
                vec![LinearRule::diff(
                    VarRef::Node(node_idx, VarAxis::Bottom),
                    VarRef::Node(target_idx, VarAxis::Top),
                    RuleOp::Eq,
                    0.0,
                    Strength::REQUIRED,
                )]
            } else {
                vec![LinearRule::diff(
                    VarRef::Node(target_idx, VarAxis::Top),
                    VarRef::Node(node_idx, VarAxis::Bottom),
                    RuleOp::Ge,
                    *gap,
                    Strength::REQUIRED,
                )]
            }
        }
        ConstraintKind::SouthOf { gap, flush, .. } => {
            if *flush {
                vec![LinearRule::diff(
                    VarRef::Node(node_idx, VarAxis::Top),
                    VarRef::Node(target_idx, VarAxis::Bottom),
                    RuleOp::Eq,
                    0.0,
                    Strength::REQUIRED,
                )]
            } else {
                vec![LinearRule::diff(
                    VarRef::Node(node_idx, VarAxis::Top),
                    VarRef::Node(target_idx, VarAxis::Bottom),
                    RuleOp::Ge,
                    *gap,
                    Strength::REQUIRED,
                )]
            }
        }
        ConstraintKind::AlignX { .. } => vec![LinearRule::new(
            vec![
                LinearTerm {
                    var: VarRef::Node(node_idx, VarAxis::Left),
                    coeff: 1.0,
                },
                LinearTerm {
                    var: VarRef::Node(node_idx, VarAxis::Right),
                    coeff: 1.0,
                },
                LinearTerm {
                    var: VarRef::Node(target_idx, VarAxis::Left),
                    coeff: -1.0,
                },
                LinearTerm {
                    var: VarRef::Node(target_idx, VarAxis::Right),
                    coeff: -1.0,
                },
            ],
            RuleOp::Eq,
            0.0,
            Strength::REQUIRED,
        )],
        ConstraintKind::AlignY { .. } => vec![LinearRule::new(
            vec![
                LinearTerm {
                    var: VarRef::Node(node_idx, VarAxis::Top),
                    coeff: 1.0,
                },
                LinearTerm {
                    var: VarRef::Node(node_idx, VarAxis::Bottom),
                    coeff: 1.0,
                },
                LinearTerm {
                    var: VarRef::Node(target_idx, VarAxis::Top),
                    coeff: -1.0,
                },
                LinearTerm {
                    var: VarRef::Node(target_idx, VarAxis::Bottom),
                    coeff: -1.0,
                },
            ],
            RuleOp::Eq,
            0.0,
            Strength::REQUIRED,
        )],
        ConstraintKind::AlignLeft { .. } => vec![LinearRule::diff(
            VarRef::Node(node_idx, VarAxis::Left),
            VarRef::Node(target_idx, VarAxis::Left),
            RuleOp::Eq,
            0.0,
            Strength::REQUIRED,
        )],
        ConstraintKind::AlignRight { .. } => vec![LinearRule::diff(
            VarRef::Node(node_idx, VarAxis::Right),
            VarRef::Node(target_idx, VarAxis::Right),
            RuleOp::Eq,
            0.0,
            Strength::REQUIRED,
        )],
        ConstraintKind::AlignTop { .. } => vec![LinearRule::diff(
            VarRef::Node(node_idx, VarAxis::Top),
            VarRef::Node(target_idx, VarAxis::Top),
            RuleOp::Eq,
            0.0,
            Strength::REQUIRED,
        )],
        ConstraintKind::AlignBottom { .. } => vec![LinearRule::diff(
            VarRef::Node(node_idx, VarAxis::Bottom),
            VarRef::Node(target_idx, VarAxis::Bottom),
            RuleOp::Eq,
            0.0,
            Strength::REQUIRED,
        )],
        ConstraintKind::Flush { side, .. } => {
            let (a, b) = match side {
                FlushSide::East => (
                    VarRef::Node(node_idx, VarAxis::Left),
                    VarRef::Node(target_idx, VarAxis::Right),
                ),
                FlushSide::West => (
                    VarRef::Node(node_idx, VarAxis::Right),
                    VarRef::Node(target_idx, VarAxis::Left),
                ),
                FlushSide::North => (
                    VarRef::Node(node_idx, VarAxis::Bottom),
                    VarRef::Node(target_idx, VarAxis::Top),
                ),
                FlushSide::South => (
                    VarRef::Node(node_idx, VarAxis::Top),
                    VarRef::Node(target_idx, VarAxis::Bottom),
                ),
            };
            vec![LinearRule::diff(a, b, RuleOp::Eq, 0.0, Strength::REQUIRED)]
        }
        ConstraintKind::Inside { pad, .. } => {
            let header_reserve = input.nodes[target_idx].header_reserve;
            build_inside_rules(node_idx, target_idx, *pad, header_reserve)
        }
    }
}

fn fallback_constraint_description(node_id: &str, kind: &ConstraintKind) -> String {
    match kind {
        ConstraintKind::EastOf { target, gap, flush } => {
            if *flush {
                format!("'{node_id}' east_of '{target}' (flush)")
            } else {
                format!("'{node_id}' east_of '{target}' (gap={gap})")
            }
        }
        ConstraintKind::WestOf { target, gap, flush } => {
            if *flush {
                format!("'{node_id}' west_of '{target}' (flush)")
            } else {
                format!("'{node_id}' west_of '{target}' (gap={gap})")
            }
        }
        ConstraintKind::NorthOf { target, gap, flush } => {
            if *flush {
                format!("'{node_id}' north_of '{target}' (flush)")
            } else {
                format!("'{node_id}' north_of '{target}' (gap={gap})")
            }
        }
        ConstraintKind::SouthOf { target, gap, flush } => {
            if *flush {
                format!("'{node_id}' south_of '{target}' (flush)")
            } else {
                format!("'{node_id}' south_of '{target}' (gap={gap})")
            }
        }
        ConstraintKind::AlignX { target } => format!("'{node_id}' align_x '{target}'"),
        ConstraintKind::AlignY { target } => format!("'{node_id}' align_y '{target}'"),
        ConstraintKind::AlignLeft { target } => format!("'{node_id}' align_left '{target}'"),
        ConstraintKind::AlignRight { target } => format!("'{node_id}' align_right '{target}'"),
        ConstraintKind::AlignTop { target } => format!("'{node_id}' align_top '{target}'"),
        ConstraintKind::AlignBottom { target } => format!("'{node_id}' align_bottom '{target}'"),
        ConstraintKind::Flush { target, side } => {
            format!("'{node_id}' flush({side:?}) '{target}'")
        }
        ConstraintKind::Inside { target, pad } => {
            format!("containment of '{node_id}' inside '{target}' (pad={pad})")
        }
    }
}

fn init_solver(n_nodes: usize, aux_count: usize) -> (Solver, Vec<[Variable; 4]>, Vec<Variable>) {
    let solver = Solver::new();
    let node_vars: Vec<[Variable; 4]> = (0..n_nodes)
        .map(|_| {
            [
                Variable::new(),
                Variable::new(),
                Variable::new(),
                Variable::new(),
            ]
        })
        .collect();
    let aux_vars: Vec<Variable> = (0..aux_count).map(|_| Variable::new()).collect();
    (solver, node_vars, aux_vars)
}

fn add_rule_ignoring_duplicate(
    solver: &mut Solver,
    rule: &LinearRule,
    node_vars: &[[Variable; 4]],
    aux_vars: &[Variable],
) -> Result<(), SolverError> {
    let constraint = rule.to_kasuari(node_vars, aux_vars);
    match solver.add_constraint(constraint) {
        Ok(()) | Err(AddConstraintError::DuplicateConstraint) => Ok(()),
        Err(AddConstraintError::UnsatisfiableConstraint) => Err(SolverError::Internal(
            String::from("unexpected unsatisfiable constraint after SAT pre-check"),
        )),
        Err(AddConstraintError::InternalSolverError(err)) => Err(SolverError::Internal(format!(
            "kasuari internal error: {err}"
        ))),
    }
}

fn rule_domain(var: VarRef) -> Option<usize> {
    match var {
        VarRef::Node(idx, VarAxis::Left | VarAxis::Right) => Some(idx * 2),
        VarRef::Node(idx, VarAxis::Top | VarAxis::Bottom) => Some(idx * 2 + 1),
        VarRef::Aux(_) => None,
    }
}

fn partition_hard_components(
    n_nodes: usize,
    groups: &[TaggedGroup],
    indices: &[usize],
) -> Vec<Vec<usize>> {
    let mut uf = UnionFind::new(n_nodes * 2);
    let mut group_rep_domain: Vec<(usize, Option<usize>)> = Vec::with_capacity(indices.len());

    for &group_idx in indices {
        let mut first_domain: Option<usize> = None;
        for rule in &groups[group_idx].rules {
            for term in &rule.terms {
                if let Some(dom) = rule_domain(term.var) {
                    if let Some(first) = first_domain {
                        uf.union(first, dom);
                    } else {
                        first_domain = Some(dom);
                    }
                }
            }
        }
        group_rep_domain.push((group_idx, first_domain));
    }

    let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut constant_groups: Vec<usize> = Vec::new();
    for (group_idx, first_domain) in group_rep_domain {
        if let Some(dom) = first_domain {
            buckets.entry(uf.find(dom)).or_default().push(group_idx);
        } else {
            constant_groups.push(group_idx);
        }
    }

    let mut components: Vec<Vec<usize>> = buckets.into_values().collect();
    if !constant_groups.is_empty() {
        components.push(constant_groups);
    }
    components.sort_by_key(|comp| (comp.len(), comp.first().copied().unwrap_or(usize::MAX)));
    components
}

fn check_hard_sat(
    n_nodes: usize,
    base_rules: &[LinearRule],
    groups: &[TaggedGroup],
    selected_indices: &[usize],
) -> Result<HardSat, SolverError> {
    let mut active_domains = vec![false; n_nodes * 2];
    for &group_idx in selected_indices {
        for rule in &groups[group_idx].rules {
            for term in &rule.terms {
                if let Some(dom) = rule_domain(term.var) {
                    active_domains[dom] = true;
                }
            }
        }
    }

    let (mut solver, node_vars, aux_vars) = init_solver(n_nodes, 0);

    for rule in base_rules {
        let touches_active = selected_indices.is_empty()
            || rule
                .terms
                .iter()
                .filter_map(|t| rule_domain(t.var))
                .any(|dom| active_domains[dom]);
        if !touches_active {
            continue;
        }
        match solver.add_constraint(rule.to_kasuari(&node_vars, &aux_vars)) {
            Ok(()) | Err(AddConstraintError::DuplicateConstraint) => {}
            Err(AddConstraintError::UnsatisfiableConstraint) => return Ok(HardSat::Unsat),
            Err(AddConstraintError::InternalSolverError(err)) => {
                return Err(SolverError::Internal(format!(
                    "kasuari internal error during base check: {err}"
                )));
            }
        }
    }

    for &group_idx in selected_indices {
        for rule in &groups[group_idx].rules {
            match solver.add_constraint(rule.to_kasuari(&node_vars, &aux_vars)) {
                Ok(()) | Err(AddConstraintError::DuplicateConstraint) => {}
                Err(AddConstraintError::UnsatisfiableConstraint) => return Ok(HardSat::Unsat),
                Err(AddConstraintError::InternalSolverError(err)) => {
                    return Err(SolverError::Internal(format!(
                        "kasuari internal error during MUS check: {err}"
                    )));
                }
            }
        }
    }

    Ok(HardSat::Sat)
}

struct MusContext<'a> {
    n_nodes: usize,
    base_rules: &'a [LinearRule],
    groups: &'a [TaggedGroup],
}

impl<'a> MusContext<'a> {
    const fn new(n_nodes: usize, base_rules: &'a [LinearRule], groups: &'a [TaggedGroup]) -> Self {
        Self {
            n_nodes,
            base_rules,
            groups,
        }
    }

    fn is_unsat(&self, selected_indices: &[usize]) -> Result<bool, SolverError> {
        Ok(
            check_hard_sat(self.n_nodes, self.base_rules, self.groups, selected_indices)?
                == HardSat::Unsat,
        )
    }
}

fn canonical_group_key(rules: &[LinearRule]) -> Vec<CanonicalRule> {
    let mut key: Vec<CanonicalRule> = rules
        .iter()
        .map(|rule| {
            let mut terms: Vec<CanonicalTerm> = rule
                .terms
                .iter()
                .map(|t| CanonicalTerm {
                    var: t.var,
                    coeff_bits: clean_zero(t.coeff).to_bits(),
                })
                .collect();
            terms.sort();
            CanonicalRule {
                op: rule.op,
                rhs_bits: clean_zero(rule.rhs).to_bits(),
                terms,
            }
        })
        .collect();
    key.sort();
    key.dedup();
    key
}

/// QuickXplain recursive 1-minimal MUS extractor over `candidates` given `background`.
///
/// Precondition: `background ∪ candidates` is unsatisfiable.
/// Postcondition: returns a subset `X ⊆ candidates` such that `background ∪ X` is
/// unsatisfiable and strictly 1-minimal (at most `2 * candidates.len() - 1` oracle calls).
fn quickxplain_with<F>(
    is_unsat: &mut F,
    background: &[usize],
    delta_non_empty: bool,
    candidates: &[usize],
) -> Result<Vec<usize>, SolverError>
where
    F: FnMut(&[usize]) -> Result<bool, SolverError>,
{
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    if delta_non_empty && is_unsat(background)? {
        return Ok(Vec::new());
    }
    if candidates.len() == 1 {
        return Ok(vec![candidates[0]]);
    }

    let mid = candidates.len() / 2;
    let (c1, c2) = candidates.split_at(mid);

    let mut bg_with_c1 = Vec::with_capacity(background.len() + c1.len());
    bg_with_c1.extend_from_slice(background);
    bg_with_c1.extend_from_slice(c1);
    let d2 = quickxplain_with(is_unsat, &bg_with_c1, !c1.is_empty(), c2)?;

    let mut bg_with_d2 = Vec::with_capacity(background.len() + d2.len());
    bg_with_d2.extend_from_slice(background);
    bg_with_d2.extend_from_slice(&d2);
    let mut d1 = quickxplain_with(is_unsat, &bg_with_d2, !d2.is_empty(), c1)?;

    d1.extend(d2);
    Ok(d1)
}

/// Extracts an exact 1-minimal Unsatisfiable Subset (MUS) from a failing candidate slice
/// via structural deduplication, `O(log N)` prefix shrinking, and exact QuickXplain
/// (`O(m log(N/m))` solver calls, never truncated before 1-minimality).
fn extract_mus(
    n_nodes: usize,
    base_rules: &[LinearRule],
    groups: &[TaggedGroup],
    candidate_indices: &[usize],
) -> Result<Vec<ConflictStatement>, SolverError> {
    if check_hard_sat(n_nodes, base_rules, groups, &[])? == HardSat::Unsat {
        return Err(SolverError::Internal(String::from(
            "base layout axioms alone are unsatisfiable",
        )));
    }

    // 1. Deduplicate structurally identical hard candidate groups (keeping first occurrence).
    let mut seen_keys: BTreeSet<Vec<CanonicalRule>> = BTreeSet::new();
    let mut dedup_indices: Vec<usize> = Vec::with_capacity(candidate_indices.len());
    for &idx in candidate_indices {
        let group = &groups[idx];
        if group.rules.is_empty() {
            continue;
        }
        if seen_keys.insert(canonical_group_key(&group.rules)) {
            dedup_indices.push(idx);
        }
    }

    if dedup_indices.is_empty() {
        return Err(SolverError::Internal(String::from(
            "overconstrained system has no hard constraint groups",
        )));
    }

    let ctx = MusContext::new(n_nodes, base_rules, groups);
    let mut is_unsat = |selected: &[usize]| ctx.is_unsat(selected);

    // 2. Monotonic binary search for the shortest failing prefix `dedup_indices[..lo]`.
    let mut lo: usize = 1;
    let mut hi: usize = dedup_indices.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if is_unsat(&dedup_indices[..mid])? {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let last_required = dedup_indices[lo - 1];
    let prefix_candidates = &dedup_indices[..lo - 1];

    // 3. Extract exact 1-minimal MUS from `prefix_candidates` given `{last_required}`.
    // Since `prefix_candidates` is SAT and `prefix_candidates ∪ {last_required}` is UNSAT,
    // `last_required` is guaranteed essential in any subset of `prefix_candidates ∪ {last_required}`.
    let mut active = if prefix_candidates.is_empty() {
        Vec::new()
    } else {
        quickxplain_with(&mut is_unsat, &[last_required], true, prefix_candidates)?
    };
    active.push(last_required);

    let mut conflicts: Vec<ConflictStatement> = active
        .into_iter()
        .map(|idx| {
            let group = &groups[idx];
            ConflictStatement {
                target_id: group.target_id.clone(),
                description: group.description.clone(),
                provenance: group.provenance.clone(),
            }
        })
        .collect();

    conflicts.sort_by(|a, b| {
        (
            a.provenance.span.line,
            a.provenance.span.col,
            a.provenance.span.byte_start,
            a.target_id.as_str(),
            a.description.as_str(),
        )
            .cmp(&(
                b.provenance.span.line,
                b.provenance.span.col,
                b.provenance.span.byte_start,
                b.target_id.as_str(),
                b.description.as_str(),
            ))
    });

    Ok(conflicts)
}

/// Builds deterministic soft preferences (auto-fit, exact preferred gaps, perpendicular alignment,
/// overlap-free sibling/component staggering, container shrink-wrap, and uniqueness anchors).
fn build_soft_rules(
    input: &SolverInput,
    id_to_idx: &BTreeMap<String, usize>,
    effective_parent: &[Option<usize>],
    effective_parent_pad: &[f64],
    seed: Option<&SoftLayoutSeed>,
) -> (Vec<LinearRule>, usize) {
    let n_nodes = input.nodes.len();
    let mut rules: Vec<LinearRule> = Vec::new();
    let mut aux_count: usize = 0;

    let mut has_children = vec![false; n_nodes];
    for parent in effective_parent.iter().flatten() {
        has_children[*parent] = true;
    }

    // Tier 1: Auto-fit leaf node sizes and preferred exact directional gaps.
    for (idx, node) in input.nodes.iter().enumerate() {
        let is_container = node.is_container || has_children[idx];
        let strength = if is_container {
            STRENGTH_CONTAINER_SHRINK
        } else {
            STRENGTH_LEAF_AUTOFIT
        };
        if node.fixed_w.is_none() {
            rules.push(LinearRule::diff(
                VarRef::Node(idx, VarAxis::Right),
                VarRef::Node(idx, VarAxis::Left),
                RuleOp::Eq,
                node.min_w,
                strength,
            ));
        }
        if node.fixed_h.is_none() {
            rules.push(LinearRule::diff(
                VarRef::Node(idx, VarAxis::Bottom),
                VarRef::Node(idx, VarAxis::Top),
                RuleOp::Eq,
                node.min_h,
                strength,
            ));
        }
    }

    // Track explicit axis positioning, hard connectivity, and canonical bidirectional peer buckets.
    let mut has_horiz_pos = vec![false; n_nodes];
    let mut has_vert_pos = vec![false; n_nodes];
    let mut x_edges: Vec<(usize, usize)> = Vec::new();
    let mut y_edges: Vec<(usize, usize)> = Vec::new();
    let mut direct_dir_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut peer_buckets: BTreeMap<(usize, PeerSide), Vec<usize>> = BTreeMap::new();
    let mut flush_peers: BTreeSet<(usize, PeerSide, usize)> = BTreeSet::new();
    let mut directional_records: Vec<(usize, usize, PeerSide, Option<f64>)> = Vec::new();

    for constraint in &input.constraints {
        let u = id_to_idx[&constraint.node_id];
        let v = id_to_idx[constraint_target(&constraint.kind)];
        match &constraint.kind {
            ConstraintKind::EastOf { gap, flush, .. } => {
                has_horiz_pos[u] = true;
                x_edges.push((u, v));
                direct_dir_pairs.insert(ordered_pair(u, v));
                peer_buckets.entry((v, PeerSide::East)).or_default().push(u);
                peer_buckets.entry((u, PeerSide::West)).or_default().push(v);
                if *flush {
                    flush_peers.insert((v, PeerSide::East, u));
                    flush_peers.insert((u, PeerSide::West, v));
                }
                directional_records.push((u, v, PeerSide::East, (!*flush).then_some(*gap)));
            }
            ConstraintKind::WestOf { gap, flush, .. } => {
                has_horiz_pos[u] = true;
                x_edges.push((u, v));
                direct_dir_pairs.insert(ordered_pair(u, v));
                peer_buckets.entry((v, PeerSide::West)).or_default().push(u);
                peer_buckets.entry((u, PeerSide::East)).or_default().push(v);
                if *flush {
                    flush_peers.insert((v, PeerSide::West, u));
                    flush_peers.insert((u, PeerSide::East, v));
                }
                directional_records.push((u, v, PeerSide::West, (!*flush).then_some(*gap)));
            }
            ConstraintKind::SouthOf { gap, flush, .. } => {
                has_vert_pos[u] = true;
                y_edges.push((u, v));
                direct_dir_pairs.insert(ordered_pair(u, v));
                peer_buckets
                    .entry((v, PeerSide::South))
                    .or_default()
                    .push(u);
                peer_buckets
                    .entry((u, PeerSide::North))
                    .or_default()
                    .push(v);
                if *flush {
                    flush_peers.insert((v, PeerSide::South, u));
                    flush_peers.insert((u, PeerSide::North, v));
                }
                directional_records.push((u, v, PeerSide::South, (!*flush).then_some(*gap)));
            }
            ConstraintKind::NorthOf { gap, flush, .. } => {
                has_vert_pos[u] = true;
                y_edges.push((u, v));
                direct_dir_pairs.insert(ordered_pair(u, v));
                peer_buckets
                    .entry((v, PeerSide::North))
                    .or_default()
                    .push(u);
                peer_buckets
                    .entry((u, PeerSide::South))
                    .or_default()
                    .push(v);
                if *flush {
                    flush_peers.insert((v, PeerSide::North, u));
                    flush_peers.insert((u, PeerSide::South, v));
                }
                directional_records.push((u, v, PeerSide::North, (!*flush).then_some(*gap)));
            }
            ConstraintKind::AlignX { .. }
            | ConstraintKind::AlignLeft { .. }
            | ConstraintKind::AlignRight { .. } => {
                has_horiz_pos[u] = true;
                has_horiz_pos[v] = true;
                x_edges.push((u, v));
            }
            ConstraintKind::AlignY { .. }
            | ConstraintKind::AlignTop { .. }
            | ConstraintKind::AlignBottom { .. } => {
                has_vert_pos[u] = true;
                has_vert_pos[v] = true;
                y_edges.push((u, v));
            }
            ConstraintKind::Flush { side, .. } => {
                let peer_side = match side {
                    FlushSide::East => PeerSide::East,
                    FlushSide::West => PeerSide::West,
                    FlushSide::North => PeerSide::North,
                    FlushSide::South => PeerSide::South,
                };
                if peer_side.is_horizontal() {
                    has_horiz_pos[u] = true;
                    x_edges.push((u, v));
                } else {
                    has_vert_pos[u] = true;
                    y_edges.push((u, v));
                }
                direct_dir_pairs.insert(ordered_pair(u, v));
                peer_buckets.entry((v, peer_side)).or_default().push(u);
                peer_buckets
                    .entry((u, peer_side.opposite()))
                    .or_default()
                    .push(v);
                flush_peers.insert((v, peer_side, u));
                flush_peers.insert((u, peer_side.opposite(), v));
                directional_records.push((u, v, peer_side, None));
            }
            ConstraintKind::Inside { .. } => {}
        }
    }

    // Deduplicate and deterministically sort peer buckets, prioritizing hard-flush peers
    // before flexible peers (breaking ties by node declaration index `0..n`).
    for (&(anchor, side), peers) in &mut peer_buckets {
        peers.sort_unstable();
        peers.dedup();
        peers.sort_by_key(|&peer| (!flush_peers.contains(&(anchor, side, peer)), peer));
    }

    // Build deterministic directional child adjacency across all four sides (including
    // symmetric inverse views so e.g. `u north_of v` also registers `v` as a South-child of `u`).
    let mut dir_children: BTreeMap<(usize, PeerSide), Vec<usize>> = BTreeMap::new();
    for &(u, v, side, _) in &directional_records {
        dir_children.entry((v, side)).or_default().push(u);
        dir_children
            .entry((u, side.opposite()))
            .or_default()
            .push(v);
    }
    for children in dir_children.values_mut() {
        children.sort_unstable();
        children.dedup();
    }

    // Tier 2: Unified peer staggering across inverse directions and perpendicular alignments.
    let mut suppress_pref_gap: BTreeSet<(usize, usize, PeerSide)> = BTreeSet::new();
    let mut suppress_perp_x: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut suppress_perp_y: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut staggered_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut staggered_dir: BTreeMap<(usize, usize), PeerSide> = BTreeMap::new();

    for (&(anchor, side), peers) in &peer_buckets {
        if peers.len() < 2 {
            continue;
        }
        let first = peers[0];
        let is_horiz_side = side.is_horizontal();
        let mut perp_peers: Vec<usize> = Vec::new();
        let mut dir_peers: Vec<usize> = Vec::new();

        for &peer in &peers[1..] {
            let perp_pinned = if is_horiz_side {
                has_vert_pos[peer]
            } else {
                has_horiz_pos[peer]
            };
            if perp_pinned {
                dir_peers.push(peer);
            } else {
                perp_peers.push(peer);
            }
            if is_horiz_side {
                suppress_perp_y.insert(ordered_pair(anchor, peer));
            } else {
                suppress_perp_x.insert(ordered_pair(anchor, peer));
            }
        }

        // Stagger unpinned peers along the perpendicular axis starting after `first`.
        let mut prev = first;
        for &curr in &perp_peers {
            let pair_key = ordered_pair(prev, curr);
            if !direct_dir_pairs.contains(&pair_key) && staggered_pairs.insert(pair_key) {
                if is_horiz_side {
                    rules.push(LinearRule::diff(
                        VarRef::Node(curr, VarAxis::Top),
                        VarRef::Node(prev, VarAxis::Bottom),
                        RuleOp::Ge,
                        input.default_gap,
                        STRENGTH_STAGGER_MIN,
                    ));
                    rules.push(LinearRule::diff(
                        VarRef::Node(curr, VarAxis::Top),
                        VarRef::Node(prev, VarAxis::Bottom),
                        RuleOp::Eq,
                        input.default_gap,
                        STRENGTH_STAGGER_EXACT,
                    ));
                    y_edges.push((curr, prev));
                } else {
                    rules.push(LinearRule::diff(
                        VarRef::Node(curr, VarAxis::Left),
                        VarRef::Node(prev, VarAxis::Right),
                        RuleOp::Ge,
                        input.default_gap,
                        STRENGTH_STAGGER_MIN,
                    ));
                    rules.push(LinearRule::diff(
                        VarRef::Node(curr, VarAxis::Left),
                        VarRef::Node(prev, VarAxis::Right),
                        RuleOp::Eq,
                        input.default_gap,
                        STRENGTH_STAGGER_EXACT,
                    ));
                    x_edges.push((curr, prev));
                }
            }
            prev = curr;
        }

        // Stagger perpendicularly pinned peers along the directional axis past the full
        // directional descendant chain of each predecessor, and suppress their
        // preferred-gap equality to `anchor` so they do not pile onto `first` or its subtree.
        if let Some(&first_dir) = dir_peers.first() {
            let mut stagger_past_chain = |pred: usize, curr: usize, allow_exact: bool| {
                // If `(pred, curr)` was already directionally staggered in an earlier bucket
                // (e.g. a diamond `hub -> {p1, p2} -> q`), suppress the anchor's preferred gap
                // to whichever peer sits further along `side`.
                if let Some(&existing_side) = staggered_dir.get(&(pred, curr)) {
                    if existing_side == side {
                        suppress_pref_gap.insert((anchor, curr, side));
                    } else if existing_side == side.opposite() {
                        suppress_pref_gap.insert((anchor, pred, side));
                    }
                }

                let empty_excl: BTreeSet<usize> = BTreeSet::new();
                let curr_descendants: BTreeSet<usize> =
                    directional_descendants(curr, side, &dir_children, &empty_excl)
                        .into_keys()
                        .collect();
                let pred_descendants =
                    directional_descendants(pred, side, &dir_children, &curr_descendants);

                let curr_parent = effective_parent[curr];
                let valid_preds: Vec<(usize, usize)> = pred_descendants
                    .iter()
                    .filter_map(|(&d, &depth)| {
                        if d != pred && effective_parent[d] != curr_parent {
                            return None;
                        }
                        let pair_key = ordered_pair(d, curr);
                        if direct_dir_pairs.contains(&pair_key)
                            || staggered_pairs.contains(&pair_key)
                        {
                            return None;
                        }
                        Some((d, depth))
                    })
                    .collect();

                if valid_preds.is_empty() {
                    return;
                }

                // Emit `STRENGTH_STAGGER_EXACT` only on a single terminal leaf of
                // `pred_descendants` (deepest BFS depth, preferring non-containers and later
                // declaration indices), leaving intermediate ancestors with only
                // `STRENGTH_STAGGER_MIN` so child chains preserve `STRENGTH_PREFERRED_GAP`.
                let exact_target: Option<usize> = if allow_exact {
                    valid_preds
                        .iter()
                        .copied()
                        .filter(|&(d, _)| {
                            dir_children.get(&(d, side)).is_none_or(|children| {
                                !children.iter().any(|&child| {
                                    pred_descendants.contains_key(&child)
                                        && (child == pred || effective_parent[child] == curr_parent)
                                })
                            })
                        })
                        .max_by_key(|&(d, depth)| {
                            let is_leaf_node = !(input.nodes[d].is_container || has_children[d]);
                            (depth, is_leaf_node, d)
                        })
                        .map(|(d, _)| d)
                } else {
                    None
                };

                let mut emitted = false;
                for (d, _) in valid_preds {
                    let pair_key = ordered_pair(d, curr);
                    if staggered_pairs.insert(pair_key) {
                        push_directional_stagger(
                            d,
                            curr,
                            side,
                            input.default_gap,
                            exact_target == Some(d),
                            &mut rules,
                        );
                        staggered_dir.insert((d, curr), side);
                        staggered_dir.insert((curr, d), side.opposite());
                        if is_horiz_side {
                            x_edges.push((curr, d));
                        } else {
                            y_edges.push((curr, d));
                        }
                        emitted = true;
                    }
                }
                if emitted {
                    suppress_pref_gap.insert((anchor, curr, side));
                }
            };

            for pred in std::iter::once(first).chain(perp_peers.iter().copied()) {
                stagger_past_chain(pred, first_dir, pred == first);
            }
            for pair in dir_peers.windows(2) {
                stagger_past_chain(pair[0], pair[1], true);
            }
        }
    }

    // Emit preferred exact directional gaps unless suppressed for a directionally staggered peer.
    for &(u, v, side, gap_opt) in &directional_records {
        let Some(gap) = gap_opt else {
            continue;
        };
        if suppress_pref_gap.contains(&(v, u, side))
            || suppress_pref_gap.contains(&(u, v, side.opposite()))
        {
            continue;
        }
        let (a, b) = match side {
            PeerSide::East => (
                VarRef::Node(u, VarAxis::Left),
                VarRef::Node(v, VarAxis::Right),
            ),
            PeerSide::West => (
                VarRef::Node(v, VarAxis::Left),
                VarRef::Node(u, VarAxis::Right),
            ),
            PeerSide::South => (
                VarRef::Node(u, VarAxis::Top),
                VarRef::Node(v, VarAxis::Bottom),
            ),
            PeerSide::North => (
                VarRef::Node(v, VarAxis::Top),
                VarRef::Node(u, VarAxis::Bottom),
            ),
        };
        rules.push(LinearRule::diff(
            a,
            b,
            RuleOp::Eq,
            gap,
            STRENGTH_PREFERRED_GAP,
        ));
    }

    // Emit soft perpendicular alignment on the first non-suppressed directional target per node.
    let mut assigned_perp_y: BTreeSet<usize> = BTreeSet::new();
    let mut assigned_perp_x: BTreeSet<usize> = BTreeSet::new();
    for &(u, v, side, _) in &directional_records {
        if side.is_horizontal() {
            if !has_vert_pos[u]
                && !suppress_perp_y.contains(&ordered_pair(u, v))
                && assigned_perp_y.insert(u)
            {
                rules.push(LinearRule::diff(
                    VarRef::Node(u, VarAxis::Top),
                    VarRef::Node(v, VarAxis::Top),
                    RuleOp::Eq,
                    0.0,
                    STRENGTH_PERP_ALIGN,
                ));
                y_edges.push((u, v));
            }
        } else if !has_horiz_pos[u]
            && !suppress_perp_x.contains(&ordered_pair(u, v))
            && assigned_perp_x.insert(u)
        {
            rules.push(LinearRule::diff(
                VarRef::Node(u, VarAxis::Left),
                VarRef::Node(v, VarAxis::Left),
                RuleOp::Eq,
                0.0,
                STRENGTH_PERP_ALIGN,
            ));
            x_edges.push((u, v));
        }
    }

    // Tier 2.5: Soft hierarchical layered layout seeding (below REQUIRED and PREFERRED_GAP).
    if let Some(layout_seed) = seed {
        apply_soft_layout_seed(
            layout_seed,
            n_nodes,
            &input.nodes,
            id_to_idx,
            &input.constraints,
            effective_parent,
            &has_horiz_pos,
            &has_vert_pos,
            &direct_dir_pairs,
            &directional_records,
            &mut x_edges,
            &mut y_edges,
            &mut rules,
            &mut aux_count,
        );
    }

    // Tier 3: Overlap-free staggering across sibling groups (shared effective parent).
    let mut sibling_groups: BTreeMap<Option<usize>, Vec<usize>> = BTreeMap::new();
    for (idx, &parent) in effective_parent.iter().enumerate() {
        sibling_groups.entry(parent).or_default().push(idx);
    }

    for (parent_opt, siblings) in &sibling_groups {
        if siblings.len() < 2 {
            continue;
        }

        let mut uf_x = UnionFind::new(n_nodes);
        let mut uf_y = UnionFind::new(n_nodes);
        let mut uf_any = UnionFind::new(n_nodes);

        // Project edges onto the sibling level so cross-subtree constraints connect sibling ancestors.
        for &(u, v) in &x_edges {
            if let (Some(su), Some(sv)) = (
                ancestor_under(u, *parent_opt, effective_parent),
                ancestor_under(v, *parent_opt, effective_parent),
            ) {
                uf_x.union(su, sv);
                uf_any.union(su, sv);
            }
        }
        for &(u, v) in &y_edges {
            if let (Some(su), Some(sv)) = (
                ancestor_under(u, *parent_opt, effective_parent),
                ancestor_under(v, *parent_opt, effective_parent),
            ) {
                uf_y.union(su, sv);
                uf_any.union(su, sv);
            }
        }

        // 3a. Siblings connected in Y but disconnected in X (e.g. `align_y`) -> stagger horizontally.
        let mut by_y: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &s in siblings {
            by_y.entry(uf_y.find(s)).or_default().push(s);
        }
        for y_members in by_y.values() {
            let x_subgroups = partition_by_uf(y_members, &mut uf_x);
            if x_subgroups.len() >= 2 {
                stagger_horizontal_groups(
                    &x_subgroups,
                    input.default_gap,
                    false,
                    &mut rules,
                    &mut aux_count,
                );
                let first_rep = x_subgroups[0][0];
                for group in &x_subgroups[1..] {
                    uf_x.union(first_rep, group[0]);
                    uf_any.union(first_rep, group[0]);
                }
            }
        }

        // 3b. Siblings connected in X but disconnected in Y (e.g. `align_x`) -> stagger vertically.
        let mut by_x: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &s in siblings {
            by_x.entry(uf_x.find(s)).or_default().push(s);
        }
        for x_members in by_x.values() {
            let y_subgroups = partition_by_uf(x_members, &mut uf_y);
            if y_subgroups.len() >= 2 {
                stagger_vertical_groups(
                    &y_subgroups,
                    input.default_gap,
                    &mut rules,
                    &mut aux_count,
                );
                let first_rep = y_subgroups[0][0];
                for group in &y_subgroups[1..] {
                    uf_y.union(first_rep, group[0]);
                    uf_any.union(first_rep, group[0]);
                }
            }
        }

        // 3c. Completely disconnected components in this sibling group -> stagger horizontally + align tops.
        let components = partition_by_uf(siblings, &mut uf_any);
        if components.len() >= 2 {
            stagger_horizontal_groups(
                &components,
                input.default_gap,
                true,
                &mut rules,
                &mut aux_count,
            );
        }
    }

    // Tier 4: Deterministic top-left pinning inside parents and global origin anchor.
    for (idx, &parent_opt) in effective_parent.iter().enumerate() {
        if let Some(parent_idx) = parent_opt {
            let pad = effective_parent_pad[idx];
            let header = input.nodes[parent_idx].header_reserve;
            rules.push(LinearRule::diff(
                VarRef::Node(idx, VarAxis::Left),
                VarRef::Node(parent_idx, VarAxis::Left),
                RuleOp::Eq,
                pad,
                STRENGTH_PARENT_PIN,
            ));
            rules.push(LinearRule::diff(
                VarRef::Node(idx, VarAxis::Top),
                VarRef::Node(parent_idx, VarAxis::Top),
                RuleOp::Eq,
                header + pad,
                STRENGTH_PARENT_PIN,
            ));
        }
    }

    rules.push(LinearRule::single(
        VarRef::Node(0, VarAxis::Left),
        RuleOp::Eq,
        0.0,
        STRENGTH_ORIGIN_ANCHOR,
    ));
    rules.push(LinearRule::single(
        VarRef::Node(0, VarAxis::Top),
        RuleOp::Eq,
        0.0,
        STRENGTH_ORIGIN_ANCHOR,
    ));

    for (idx, parent_opt) in effective_parent.iter().enumerate().take(n_nodes).skip(1) {
        // Children inside containers are already pinned to their parent's top-left by
        // `STRENGTH_PARENT_PIN`; skip redundant origin gravity on contained nodes.
        if parent_opt.is_some() {
            continue;
        }
        rules.push(LinearRule::single(
            VarRef::Node(idx, VarAxis::Left),
            RuleOp::Eq,
            0.0,
            STRENGTH_FALLBACK_GRAVITY,
        ));
        rules.push(LinearRule::single(
            VarRef::Node(idx, VarAxis::Top),
            RuleOp::Eq,
            0.0,
            STRENGTH_FALLBACK_GRAVITY,
        ));
    }

    let mut tier_counts: BTreeMap<u64, usize> = BTreeMap::new();
    for rule in &mut rules {
        if let Some(units) = base_tier_units(rule.strength) {
            let seq = tier_counts.entry(units).or_insert(0);
            rule.strength = perturb_dyadic(units, *seq);
            *seq += 1;
        }
    }

    (rules, aux_count)
}

/// Computes transitive reachability on a small directed adjacency list.
fn compute_transitive_lt(n_nodes: usize, adj: &[Vec<usize>]) -> Vec<BTreeSet<usize>> {
    let mut reach: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_nodes];
    for start in 0..n_nodes {
        if adj[start].is_empty() {
            continue;
        }
        let mut queue: VecDeque<usize> = VecDeque::new();
        for &next in &adj[start] {
            if reach[start].insert(next) {
                queue.push_back(next);
            }
        }
        while let Some(curr) = queue.pop_front() {
            for &next in &adj[curr] {
                if reach[start].insert(next) {
                    queue.push_back(next);
                }
            }
        }
    }
    reach
}

/// Reads raw `[left, top, right, bottom]` rectangles from an active `kasuari::Solver`.
fn read_raw_rects(solver: &Solver, node_vars: &[[Variable; 4]]) -> Vec<[f64; 4]> {
    let mut raw_rects = Vec::with_capacity(node_vars.len());
    for vars in node_vars {
        let l = solver.get_value(vars[VarAxis::Left.index()]);
        let r = solver.get_value(vars[VarAxis::Right.index()]);
        let t = solver.get_value(vars[VarAxis::Top.index()]);
        let b = solver.get_value(vars[VarAxis::Bottom.index()]);
        raw_rects.push([l, t, r, b]);
    }
    raw_rects
}

type SolvedSystem = (Solver, Vec<[Variable; 4]>, Vec<Variable>);

/// Builds and solves a fresh `kasuari::Solver` populated with base, hard user, and soft rules.
fn build_solved_system(
    n_nodes: usize,
    base_rules: &[LinearRule],
    groups: &[TaggedGroup],
    soft_rules: &[LinearRule],
    aux_count: usize,
) -> Result<SolvedSystem, SolverError> {
    let (mut solver, node_vars, aux_vars) = init_solver(n_nodes, aux_count);
    for rule in base_rules {
        add_rule_ignoring_duplicate(&mut solver, rule, &node_vars, &aux_vars)?;
    }
    for group in groups {
        for rule in &group.rules {
            add_rule_ignoring_duplicate(&mut solver, rule, &node_vars, &aux_vars)?;
        }
    }
    for rule in soft_rules {
        add_rule_ignoring_duplicate(&mut solver, rule, &node_vars, &aux_vars)?;
    }
    Ok((solver, node_vars, aux_vars))
}

/// Solves a fresh `kasuari::Solver` instance with base, hard user, and soft rules,
/// returning raw `[left, top, right, bottom]` rectangles for every node.
fn solve_raw_rects(
    n_nodes: usize,
    base_rules: &[LinearRule],
    groups: &[TaggedGroup],
    soft_rules: &[LinearRule],
    aux_count: usize,
) -> Result<Vec<[f64; 4]>, SolverError> {
    let (solver, node_vars, _aux_vars) =
        build_solved_system(n_nodes, base_rules, groups, soft_rules, aux_count)?;
    Ok(read_raw_rects(&solver, &node_vars))
}

/// Incrementally adds a soft trial constraint, returning `true` when newly inserted.
fn add_trial_constraint(solver: &mut Solver, constraint: Constraint) -> Result<bool, SolverError> {
    match solver.add_constraint(constraint) {
        Ok(()) => Ok(true),
        Err(AddConstraintError::DuplicateConstraint) => Ok(false),
        Err(AddConstraintError::UnsatisfiableConstraint) => Err(SolverError::Internal(
            String::from("unexpected unsatisfiable soft repair constraint"),
        )),
        Err(AddConstraintError::InternalSolverError(err)) => Err(SolverError::Internal(format!(
            "kasuari internal error during repair add: {err}"
        ))),
    }
}

/// Removes a previously inserted soft trial constraint from the active solver.
fn remove_trial_constraint(
    solver: &mut Solver,
    constraint: &Constraint,
) -> Result<(), SolverError> {
    match solver.remove_constraint(constraint) {
        Ok(()) => Ok(()),
        Err(RemoveConstraintError::UnknownConstraint) => Err(SolverError::Internal(String::from(
            "missing soft trial constraint during repair removal",
        ))),
        Err(RemoveConstraintError::InternalSolverError(err)) => Err(SolverError::Internal(
            format!("kasuari internal error during repair remove: {err}"),
        )),
    }
}

/// Returns all canonically sorted overlapping sibling pairs `(i, j)` (`i < j`).
fn find_sibling_overlaps(
    raw_rects: &[[f64; 4]],
    effective_parent: &[Option<usize>],
) -> Vec<(usize, usize)> {
    let mut overlaps = Vec::new();
    let n = raw_rects.len();
    for i in 0..n {
        let [il, it, ir, ib] = raw_rects[i];
        for j in (i + 1)..n {
            if effective_parent[i] != effective_parent[j] {
                continue;
            }
            let [jl, jt, jr, jb] = raw_rects[j];
            let ox = ir.min(jr) - il.max(jl);
            let oy = ib.min(jb) - it.max(jt);
            if ox > HARD_BOUND_TOLERANCE && oy > HARD_BOUND_TOLERANCE {
                overlaps.push((i, j));
            }
        }
    }
    overlaps
}

/// Builds global hard transitive precedence sets and alignment equivalence classes
/// across both axes from user constraints.
fn build_hard_axis_relations(
    n_nodes: usize,
    id_to_idx: &BTreeMap<String, usize>,
    constraints: &[SolverConstraint],
) -> (
    Vec<BTreeSet<usize>>,
    Vec<BTreeSet<usize>>,
    UnionFind,
    UnionFind,
) {
    let mut x_lt_adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut y_lt_adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut x_align = UnionFind::new(n_nodes);
    let mut y_align = UnionFind::new(n_nodes);
    for c in constraints {
        let u = id_to_idx[&c.node_id];
        let v = id_to_idx[constraint_target(&c.kind)];
        match &c.kind {
            ConstraintKind::EastOf { .. }
            | ConstraintKind::Flush {
                side: FlushSide::East,
                ..
            } => x_lt_adj[v].push(u),
            ConstraintKind::WestOf { .. }
            | ConstraintKind::Flush {
                side: FlushSide::West,
                ..
            } => x_lt_adj[u].push(v),
            ConstraintKind::SouthOf { .. }
            | ConstraintKind::Flush {
                side: FlushSide::South,
                ..
            } => y_lt_adj[v].push(u),
            ConstraintKind::NorthOf { .. }
            | ConstraintKind::Flush {
                side: FlushSide::North,
                ..
            } => y_lt_adj[u].push(v),
            ConstraintKind::AlignX { .. }
            | ConstraintKind::AlignLeft { .. }
            | ConstraintKind::AlignRight { .. } => {
                x_align.union(u, v);
            }
            ConstraintKind::AlignY { .. }
            | ConstraintKind::AlignTop { .. }
            | ConstraintKind::AlignBottom { .. } => {
                y_align.union(u, v);
            }
            ConstraintKind::Inside { .. } => {}
        }
    }
    let x_lt = compute_transitive_lt(n_nodes, &x_lt_adj);
    let y_lt = compute_transitive_lt(n_nodes, &y_lt_adj);
    (x_lt, y_lt, x_align, y_align)
}

/// Projects global alignment equivalence classes and directional precedence onto the
/// direct children of `scope_parent_idx`.
fn project_axis_relations_to_scope(
    n_nodes: usize,
    scope_parent_idx: Option<usize>,
    effective_parent: &[Option<usize>],
    global_align: &mut UnionFind,
    global_lt: &[BTreeSet<usize>],
) -> (UnionFind, Vec<BTreeSet<usize>>) {
    let mut scope_align = UnionFind::new(n_nodes);
    let mut rep_by_global: BTreeMap<usize, usize> = BTreeMap::new();
    for k in 0..n_nodes {
        if let Some(child) = ancestor_under(k, scope_parent_idx, effective_parent) {
            let root = global_align.find(k);
            match rep_by_global.get(&root) {
                Some(&first) => scope_align.union(first, child),
                None => {
                    rep_by_global.insert(root, child);
                }
            }
        }
    }

    let mut scope_lt_adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for (u, targets) in global_lt.iter().enumerate().take(n_nodes) {
        let Some(su) = ancestor_under(u, scope_parent_idx, effective_parent) else {
            continue;
        };
        for &v in targets {
            if let Some(sv) = ancestor_under(v, scope_parent_idx, effective_parent)
                && su != sv
            {
                scope_lt_adj[su].push(sv);
            }
        }
    }
    let scope_lt = compute_transitive_lt(n_nodes, &scope_lt_adj);
    (scope_align, scope_lt)
}

/// Layer 2 + Layer 3 overlap repair for seeded layouts:
/// 1. When initial overlaps are within `layer2_repair_budget(n_solid_nodes)`, reuses the active
///    `kasuari::Solver` incrementally to test paired `(>= gap, == gap)` perpendicular-first
///    separation rules at `STRENGTH_REPAIR_SOFT (640.0)` (preserving
///    `STRENGTH_PREFERRED_GAP=768.0` where feasible), escalating to
///    `STRENGTH_REPAIR_STRONG (896.0)` only when needed, capped by the budget returned from
///    `layer2_repair_budget`.
/// 2. If any overlap still remains (or Layer 2 was skipped for heavy tangling), falls back
///    selectively by dropping only the overlapping scope(s) from the seed, and finally to
///    the full manual Tier 3 solve.
#[expect(
    clippy::too_many_arguments,
    reason = "repair orchestrates existing solve_layout_with_seed state without redundant copies"
)]
fn repair_or_fallback_seeded_layout(
    input: &SolverInput,
    id_to_idx: &BTreeMap<String, usize>,
    effective_parent: &[Option<usize>],
    effective_parent_pad: &[f64],
    base_rules: &[LinearRule],
    groups: &[TaggedGroup],
    solver: &mut Solver,
    node_vars: &[[Variable; 4]],
    aux_vars: &[Variable],
    seed: &SoftLayoutSeed,
    initial_rects: Vec<[f64; 4]>,
) -> Result<Vec<[f64; 4]>, SolverError> {
    let n_nodes = input.nodes.len();
    let n_solid_nodes = input.nodes.iter().filter(|n| !n.is_container).count();
    let (global_x_lt, global_y_lt, mut global_x_align, mut global_y_align) =
        build_hard_axis_relations(n_nodes, id_to_idx, &input.constraints);
    let (primary_lo, primary_hi, perp_lo, perp_hi) = match seed.dir {
        SoftSeedDir::Lr => (VarAxis::Left, VarAxis::Right, VarAxis::Top, VarAxis::Bottom),
        SoftSeedDir::Tb => (VarAxis::Top, VarAxis::Bottom, VarAxis::Left, VarAxis::Right),
    };
    let repair_gap = if seed.node_gap > 0.0 {
        seed.node_gap
    } else {
        input.default_gap
    };

    let mut curr_rects = initial_rects;
    let mut curr_overlaps = find_sibling_overlaps(&curr_rects, effective_parent);
    let mut best_rects = curr_rects.clone();
    let mut best_overlaps = curr_overlaps.clone();
    let mut unfixable: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut seen_states: BTreeSet<Vec<(usize, usize)>> = BTreeSet::new();
    seen_states.insert(curr_overlaps.clone());

    type ScopeAxisRels = (
        UnionFind,
        Vec<BTreeSet<usize>>,
        UnionFind,
        Vec<BTreeSet<usize>>,
    );
    type RepairTrial = (Constraint, Constraint, Vec<[f64; 4]>, Vec<(usize, usize)>);
    let mut scope_cache: BTreeMap<Option<usize>, ScopeAxisRels> = BTreeMap::new();

    let (max_layer2_overlaps, max_iters, max_trials) = layer2_repair_budget(n_solid_nodes);

    if curr_overlaps.len() <= max_layer2_overlaps {
        let mut trials_used = 0usize;
        let mut repair_iter = 0usize;

        for _ in 0..max_iters {
            if trials_used >= max_trials {
                break;
            }
            let Some(&(u, v)) = curr_overlaps.iter().find(|p| !unfixable.contains(*p)) else {
                break;
            };
            let parent_opt = effective_parent[u];
            let (scope_primary_align, scope_primary_lt, scope_perp_align, scope_perp_lt) =
                scope_cache.entry(parent_opt).or_insert_with(|| {
                    let (xa, xlt) = project_axis_relations_to_scope(
                        n_nodes,
                        parent_opt,
                        effective_parent,
                        &mut global_x_align,
                        &global_x_lt,
                    );
                    let (ya, ylt) = project_axis_relations_to_scope(
                        n_nodes,
                        parent_opt,
                        effective_parent,
                        &mut global_y_align,
                        &global_y_lt,
                    );
                    match seed.dir {
                        SoftSeedDir::Lr => (xa, xlt, ya, ylt),
                        SoftSeedDir::Tb => (ya, ylt, xa, xlt),
                    }
                });

            let same_perp = scope_perp_align.find(u) == scope_perp_align.find(v);
            let same_primary = scope_primary_align.find(u) == scope_primary_align.find(v);

            let mut accepted: Option<RepairTrial> = None;
            for ge_units in [UNITS_REPAIR_SOFT, UNITS_REPAIR_STRONG] {
                if trials_used >= max_trials {
                    break;
                }
                let ge_strength = perturb_dyadic(ge_units, repair_iter);
                let eq_strength = perturb_dyadic(UNITS_REPAIR_EXACT, repair_iter);
                let mut candidates: Vec<(LinearRule, LinearRule)> = Vec::with_capacity(4);
                let push_pair = |out: &mut Vec<(LinearRule, LinearRule)>, a: VarRef, b: VarRef| {
                    out.push((
                        LinearRule::diff(a, b, RuleOp::Ge, repair_gap, ge_strength),
                        LinearRule::diff(a, b, RuleOp::Eq, repair_gap, eq_strength),
                    ));
                };
                if !same_perp {
                    if !scope_perp_lt[v].contains(&u) {
                        push_pair(
                            &mut candidates,
                            VarRef::Node(v, perp_lo),
                            VarRef::Node(u, perp_hi),
                        );
                    }
                    if !scope_perp_lt[u].contains(&v) {
                        push_pair(
                            &mut candidates,
                            VarRef::Node(u, perp_lo),
                            VarRef::Node(v, perp_hi),
                        );
                    }
                }
                if !same_primary {
                    if !scope_primary_lt[v].contains(&u) {
                        push_pair(
                            &mut candidates,
                            VarRef::Node(v, primary_lo),
                            VarRef::Node(u, primary_hi),
                        );
                    }
                    if !scope_primary_lt[u].contains(&v) {
                        push_pair(
                            &mut candidates,
                            VarRef::Node(u, primary_lo),
                            VarRef::Node(v, primary_hi),
                        );
                    }
                }

                let mut best_cand: Option<RepairTrial> = None;
                for (ge_rule, eq_rule) in candidates {
                    if trials_used >= max_trials {
                        break;
                    }
                    trials_used += 1;
                    let c_ge = ge_rule.to_kasuari(node_vars, aux_vars);
                    let c_eq = eq_rule.to_kasuari(node_vars, aux_vars);
                    let added_ge = add_trial_constraint(solver, c_ge.clone())?;
                    let added_eq = add_trial_constraint(solver, c_eq.clone())?;
                    let trial_rects = read_raw_rects(solver, node_vars);
                    if added_eq {
                        remove_trial_constraint(solver, &c_eq)?;
                    }
                    if added_ge {
                        remove_trial_constraint(solver, &c_ge)?;
                    }
                    let trial_overlaps = find_sibling_overlaps(&trial_rects, effective_parent);
                    let pair_resolved = !trial_overlaps.contains(&(u, v));
                    let acceptable = pair_resolved
                        && (trial_overlaps.len() < curr_overlaps.len()
                            || (trial_overlaps.len() == curr_overlaps.len()
                                && !seen_states.contains(&trial_overlaps)));
                    if acceptable
                        && best_cand
                            .as_ref()
                            .is_none_or(|(_, _, _, prev)| trial_overlaps.len() < prev.len())
                    {
                        best_cand = Some((c_ge, c_eq, trial_rects, trial_overlaps));
                        if best_cand
                            .as_ref()
                            .is_some_and(|(_, _, _, ov)| ov.is_empty())
                        {
                            break;
                        }
                    }
                }
                if best_cand.is_some() {
                    accepted = best_cand;
                    break;
                }
            }

            if let Some((c_ge, c_eq, next_rects, next_overlaps)) = accepted {
                add_trial_constraint(solver, c_ge)?;
                add_trial_constraint(solver, c_eq)?;
                repair_iter += 1;
                seen_states.insert(next_overlaps.clone());
                curr_rects = next_rects;
                curr_overlaps = next_overlaps;
                if curr_overlaps.len() < best_overlaps.len() {
                    best_rects = curr_rects.clone();
                    best_overlaps = curr_overlaps.clone();
                }
                if best_overlaps.is_empty() {
                    return Ok(best_rects);
                }
            } else {
                unfixable.insert((u, v));
            }
        }
    }

    // Layer 3a: Scope-selective unseeded fallback (keep clean scopes layered).
    if !best_overlaps.is_empty() {
        let bad_scopes: BTreeSet<Option<String>> = best_overlaps
            .iter()
            .map(|&(u, _)| effective_parent[u].map(|pid| input.nodes[pid].id.clone()))
            .collect();
        let pruned_scopes = seed
            .scopes
            .iter()
            .filter(|(scope_parent, _)| !bad_scopes.contains(scope_parent))
            .cloned()
            .collect::<Vec<_>>();
        if !pruned_scopes.is_empty() && pruned_scopes.len() < seed.scopes.len() {
            let pruned_seed = SoftLayoutSeed {
                dir: seed.dir,
                rank_gap: seed.rank_gap,
                node_gap: seed.node_gap,
                scopes: pruned_scopes,
            };
            let (pruned_soft, pruned_aux) = build_soft_rules(
                input,
                id_to_idx,
                effective_parent,
                effective_parent_pad,
                Some(&pruned_seed),
            );
            let pruned_rects =
                solve_raw_rects(n_nodes, base_rules, groups, &pruned_soft, pruned_aux)?;
            let pruned_overlaps = find_sibling_overlaps(&pruned_rects, effective_parent);
            if pruned_overlaps.len() < best_overlaps.len() {
                best_rects = pruned_rects;
                best_overlaps = pruned_overlaps;
            }
        }
    }

    // Layer 3b: Full unseeded manual Tier 3 safety net.
    if !best_overlaps.is_empty() {
        let (manual_soft, manual_aux) = build_soft_rules(
            input,
            id_to_idx,
            effective_parent,
            effective_parent_pad,
            None,
        );
        let manual_rects = solve_raw_rects(n_nodes, base_rules, groups, &manual_soft, manual_aux)?;
        let manual_overlaps = find_sibling_overlaps(&manual_rects, effective_parent);
        if manual_overlaps.len() < best_overlaps.len() {
            best_rects = manual_rects;
        }
    }

    Ok(best_rects)
}

/// Deterministically orders `row` by `class_primary_lt` on `scope_primary_align` roots,
/// breaking ties by original position in `row`. Any remaining cycle members are appended
/// in original order so ordering is total and deterministic.
fn topo_order_row_by_class(
    row: &mut Vec<usize>,
    scope_primary_align: &mut UnionFind,
    class_primary_lt: &[BTreeSet<usize>],
) {
    let len = row.len();
    if len < 2 {
        return;
    }
    let roots: Vec<usize> = row.iter().map(|&u| scope_primary_align.find(u)).collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); len];
    let mut indegree: Vec<usize> = vec![0; len];
    for i in 0..len {
        for j in 0..len {
            if i == j || roots[i] == roots[j] {
                continue;
            }
            if class_primary_lt[roots[i]].contains(&roots[j])
                && !class_primary_lt[roots[j]].contains(&roots[i])
            {
                adj[i].push(j);
                indegree[j] += 1;
            }
        }
    }
    let mut ready: BTreeSet<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(idx, &deg)| (deg == 0).then_some(idx))
        .collect();
    let mut emitted = vec![false; len];
    let mut ordered: Vec<usize> = Vec::with_capacity(len);
    while let Some(pos) = ready.pop_first() {
        emitted[pos] = true;
        ordered.push(row[pos]);
        for &next in &adj[pos] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                ready.insert(next);
            }
        }
    }
    if ordered.len() < len {
        for (idx, &node) in row.iter().enumerate() {
            if !emitted[idx] {
                ordered.push(node);
            }
        }
    }
    *row = ordered;
}

/// Emits soft layered rank and within-rank ordering hints strictly below `Strength::REQUIRED`
/// and `STRENGTH_PREFERRED_GAP`, merging hard primary-aligned equivalence classes into their
/// minimum rank, partitioning within-rank perpendicular-aligned rows, omitting any class
/// whose hard primary constraints contradict the seeded rank ordering, and registering
/// connectivity only for pairs where separation rules were actually emitted.
#[expect(
    clippy::too_many_arguments,
    reason = "soft seed builder integrates directly with build_soft_rules axis state without extra wrapper structs"
)]
fn apply_soft_layout_seed(
    seed: &SoftLayoutSeed,
    n_nodes: usize,
    nodes: &[SolverNodeSpec],
    id_to_idx: &BTreeMap<String, usize>,
    constraints: &[SolverConstraint],
    effective_parent: &[Option<usize>],
    has_horiz_pos: &[bool],
    has_vert_pos: &[bool],
    direct_dir_pairs: &BTreeSet<(usize, usize)>,
    directional_records: &[(usize, usize, PeerSide, Option<f64>)],
    x_edges: &mut Vec<(usize, usize)>,
    y_edges: &mut Vec<(usize, usize)>,
    rules: &mut Vec<LinearRule>,
    aux_count: &mut usize,
) {
    let (x_lt, y_lt, mut global_x_align, mut global_y_align) =
        build_hard_axis_relations(n_nodes, id_to_idx, constraints);

    let (
        primary_lo,
        primary_hi,
        perp_lo,
        perp_hi,
        global_primary_align,
        global_perp_align,
        global_primary_lt,
        global_perp_lt,
        has_primary_pos,
        has_perp_pos,
    ) = match seed.dir {
        SoftSeedDir::Lr => (
            VarAxis::Left,
            VarAxis::Right,
            VarAxis::Top,
            VarAxis::Bottom,
            &mut global_x_align,
            &mut global_y_align,
            &x_lt,
            &y_lt,
            has_horiz_pos,
            has_vert_pos,
        ),
        SoftSeedDir::Tb => (
            VarAxis::Top,
            VarAxis::Bottom,
            VarAxis::Left,
            VarAxis::Right,
            &mut global_y_align,
            &mut global_x_align,
            &y_lt,
            &x_lt,
            has_vert_pos,
            has_horiz_pos,
        ),
    };

    for (scope_parent, layers) in &seed.scopes {
        let scope_parent_idx = match scope_parent {
            None => None,
            Some(pid) => match id_to_idx.get(pid) {
                Some(&idx) => Some(idx),
                None => continue,
            },
        };

        let mut resolved: Vec<(usize, usize, usize, &str)> = Vec::with_capacity(layers.len());
        for (node_id, &(rank, order)) in layers {
            if let Some(&idx) = id_to_idx.get(node_id) {
                resolved.push((idx, rank, order, node_id.as_str()));
            }
        }
        if resolved.len() < 2 {
            continue;
        }

        // Project global alignment equivalence classes and directional reachability
        // onto direct children of this scope.
        let (mut scope_primary_align, scope_primary_lt) = project_axis_relations_to_scope(
            n_nodes,
            scope_parent_idx,
            effective_parent,
            global_primary_align,
            global_primary_lt,
        );
        let (mut scope_perp_align, scope_perp_lt) = project_axis_relations_to_scope(
            n_nodes,
            scope_parent_idx,
            effective_parent,
            global_perp_align,
            global_perp_lt,
        );

        // Lift `scope_primary_lt` onto `scope_primary_align` equivalence-class roots.
        let mut class_adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
        for &(u, _, _, _) in &resolved {
            let ru = scope_primary_align.find(u);
            for &v in &scope_primary_lt[u] {
                let rv = scope_primary_align.find(v);
                if ru != rv {
                    class_adj[ru].push(rv);
                }
            }
        }
        let class_primary_lt = compute_transitive_lt(n_nodes, &class_adj);

        // Lift `scope_perp_lt` onto `scope_perp_align` equivalence-class roots.
        let mut perp_class_adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
        for &(u, _, _, _) in &resolved {
            let ru = scope_perp_align.find(u);
            for &v in &scope_perp_lt[u] {
                let rv = scope_perp_align.find(v);
                if ru != rv {
                    perp_class_adj[ru].push(rv);
                }
            }
        }
        let class_perp_lt = compute_transitive_lt(n_nodes, &perp_class_adj);

        // Step 1: Merge each hard primary-alignment class into its minimum seeded rank.
        let mut class_min_rank: BTreeMap<usize, usize> = BTreeMap::new();
        for &(idx, orig_rank, _, _) in &resolved {
            let root = scope_primary_align.find(idx);
            class_min_rank
                .entry(root)
                .and_modify(|r| {
                    if orig_rank < *r {
                        *r = orig_rank;
                    }
                })
                .or_insert(orig_rank);
        }
        let merged: Vec<(usize, usize, usize, usize, &str)> = resolved
            .iter()
            .map(|&(idx, orig_rank, orig_order, node_id)| {
                let root = scope_primary_align.find(idx);
                (idx, class_min_rank[&root], orig_rank, orig_order, node_id)
            })
            .collect();

        // Step 1b: Compute one scope-consistent global topological order over all
        // `scope_perp_align` classes (reconciling both within-rank directional rules and
        // cross-rank opposing alignments while preserving Sugiyama order when unconstrained).
        let mut perp_class_pref: BTreeMap<usize, (usize, usize, usize, &str)> = BTreeMap::new();
        for &(idx, merged_rank, orig_rank, orig_order, node_id) in &merged {
            let root = scope_perp_align.find(idx);
            let key = (merged_rank, orig_rank, orig_order, node_id);
            perp_class_pref
                .entry(root)
                .and_modify(|existing| {
                    if key < *existing {
                        *existing = key;
                    }
                })
                .or_insert(key);
        }
        let perp_roots: Vec<usize> = perp_class_pref.keys().copied().collect();
        let perp_root_pos: BTreeMap<usize, usize> = perp_roots
            .iter()
            .enumerate()
            .map(|(pos, &root)| (root, pos))
            .collect();
        let n_perp = perp_roots.len();
        let mut p_adj: Vec<Vec<usize>> = vec![Vec::new(); n_perp];
        let mut p_indeg: Vec<usize> = vec![0; n_perp];
        for i in 0..n_perp {
            for j in 0..n_perp {
                if i == j {
                    continue;
                }
                let ri = perp_roots[i];
                let rj = perp_roots[j];
                if class_perp_lt[ri].contains(&rj) && !class_perp_lt[rj].contains(&ri) {
                    p_adj[i].push(j);
                    p_indeg[j] += 1;
                }
            }
        }
        type PerpQueueEntry<'a> = ((usize, usize, usize, &'a str), usize);
        let mut p_ready: BTreeSet<PerpQueueEntry<'_>> = p_indeg
            .iter()
            .enumerate()
            .filter_map(|(i, &deg)| (deg == 0).then_some((perp_class_pref[&perp_roots[i]], i)))
            .collect();
        let mut p_emitted = vec![false; n_perp];
        let mut perp_class_order: BTreeMap<usize, usize> = BTreeMap::new();
        let mut next_order = 0usize;
        while let Some((_pref, i)) = p_ready.pop_first() {
            p_emitted[i] = true;
            perp_class_order.insert(perp_roots[i], next_order);
            next_order += 1;
            for &next in &p_adj[i] {
                p_indeg[next] -= 1;
                if p_indeg[next] == 0 {
                    p_ready.insert((perp_class_pref[&perp_roots[next]], next));
                }
            }
        }
        if next_order < n_perp {
            let mut remaining: Vec<PerpQueueEntry<'_>> = (0..n_perp)
                .filter(|&i| !p_emitted[i])
                .map(|i| (perp_class_pref[&perp_roots[i]], i))
                .collect();
            remaining.sort();
            for (_pref, i) in remaining {
                let _ = perp_root_pos[&perp_roots[i]];
                perp_class_order.insert(perp_roots[i], next_order);
                next_order += 1;
            }
        }

        // Step 2: Identify alignment classes whose hard primary-axis constraints contradict
        // the merged rank direction OR squeeze across intervening ranks below their minimum
        // primary extent, propagating omission to the whole equivalence class.
        let mut omitted_roots: BTreeSet<usize> = BTreeSet::new();
        let mut merged_rank_by_node: BTreeMap<usize, usize> = BTreeMap::new();
        let mut min_rank_span: BTreeMap<usize, f64> = BTreeMap::new();
        for &(u, rank_u, _, _, _) in &merged {
            merged_rank_by_node.insert(u, rank_u);
            let ext = match seed.dir {
                SoftSeedDir::Lr => nodes[u].fixed_w.unwrap_or(nodes[u].min_w),
                SoftSeedDir::Tb => nodes[u].fixed_h.unwrap_or(nodes[u].min_h),
            };
            min_rank_span
                .entry(rank_u)
                .and_modify(|cur| {
                    if ext < *cur {
                        *cur = ext;
                    }
                })
                .or_insert(ext);
            for &(v, rank_v, _, _, _) in &merged {
                if rank_u < rank_v {
                    let ru = scope_primary_align.find(u);
                    let rv = scope_primary_align.find(v);
                    if ru != rv && class_primary_lt[rv].contains(&ru) {
                        let omit_root = if has_primary_pos[v] && !has_primary_pos[u] {
                            rv
                        } else if has_primary_pos[u] && !has_primary_pos[v] {
                            ru
                        } else {
                            rv
                        };
                        omitted_roots.insert(omit_root);
                    }
                }
            }
        }
        for &(subj, target, side, gap_opt) in directional_records {
            let ordered = match (seed.dir, side) {
                (SoftSeedDir::Lr, PeerSide::East) | (SoftSeedDir::Tb, PeerSide::South) => {
                    Some((target, subj))
                }
                (SoftSeedDir::Lr, PeerSide::West) | (SoftSeedDir::Tb, PeerSide::North) => {
                    Some((subj, target))
                }
                _ => None,
            };
            let Some((lo_node, hi_node)) = ordered else {
                continue;
            };
            let (Some(su), Some(sv)) = (
                ancestor_under(lo_node, scope_parent_idx, effective_parent),
                ancestor_under(hi_node, scope_parent_idx, effective_parent),
            ) else {
                continue;
            };
            if su == sv {
                continue;
            }
            let (Some(&rank_u), Some(&rank_v)) =
                (merged_rank_by_node.get(&su), merged_rank_by_node.get(&sv))
            else {
                continue;
            };
            let next_rank = rank_u.saturating_add(1);
            if next_rank < rank_v {
                let intervening_min: f64 = min_rank_span
                    .range(next_rank..rank_v)
                    .map(|(_, &ext)| ext)
                    .sum();
                let gap = gap_opt.unwrap_or(0.0);
                if intervening_min > 0.0 && gap < intervening_min - HARD_BOUND_TOLERANCE {
                    let ru = scope_primary_align.find(su);
                    let rv = scope_primary_align.find(sv);
                    if ru != rv {
                        let omit_root = if has_primary_pos[sv] && !has_primary_pos[su] {
                            rv
                        } else if has_primary_pos[su] && !has_primary_pos[sv] {
                            ru
                        } else {
                            rv
                        };
                        omitted_roots.insert(omit_root);
                    }
                }
            }
        }

        let mut by_rank: BTreeMap<usize, Vec<(usize, usize, usize, &str)>> = BTreeMap::new();
        for (idx, merged_rank, orig_rank, orig_order, node_id) in merged {
            if omitted_roots.contains(&scope_primary_align.find(idx)) {
                continue;
            }
            by_rank
                .entry(merged_rank)
                .or_default()
                .push((orig_rank, orig_order, idx, node_id));
        }

        let mut rank_entries: Vec<(VarRef, VarRef, usize)> = Vec::with_capacity(by_rank.len());

        for mut members in by_rank.into_values() {
            if members.is_empty() {
                continue;
            }
            members.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.3.cmp(b.3))
            });
            let node_indices: Vec<usize> = members.iter().map(|&(_, _, idx, _)| idx).collect();

            let mut primary_class_counts: BTreeMap<usize, usize> = BTreeMap::new();
            for &idx in &node_indices {
                *primary_class_counts
                    .entry(scope_primary_align.find(idx))
                    .or_insert(0) += 1;
            }

            let mut perp_rows = partition_by_uf(&node_indices, &mut scope_perp_align);
            perp_rows.sort_by_key(|row| perp_class_order[&scope_perp_align.find(row[0])]);
            for row in &mut perp_rows {
                topo_order_row_by_class(row, &mut scope_primary_align, &class_primary_lt);
            }

            // Allocate per-rank primary bounding variables (or reuse single node bounds).
            let (rank_min, rank_max) = if node_indices.len() == 1 {
                let u = node_indices[0];
                (VarRef::Node(u, primary_lo), VarRef::Node(u, primary_hi))
            } else {
                let lo_var = VarRef::Aux(*aux_count);
                *aux_count += 1;
                let hi_var = VarRef::Aux(*aux_count);
                *aux_count += 1;

                for row in &perp_rows {
                    for (pos_in_row, &u) in row.iter().enumerate() {
                        rules.push(LinearRule::diff(
                            lo_var,
                            VarRef::Node(u, primary_lo),
                            RuleOp::Le,
                            0.0,
                            STRENGTH_SEED_SEP,
                        ));
                        rules.push(LinearRule::diff(
                            hi_var,
                            VarRef::Node(u, primary_hi),
                            RuleOp::Ge,
                            0.0,
                            STRENGTH_SEED_SEP,
                        ));
                        let has_same_rank_primary_order = node_indices.iter().any(|&other| {
                            other != u
                                && (scope_primary_lt[u].contains(&other)
                                    || scope_primary_lt[other].contains(&u))
                        });
                        let class_size = primary_class_counts[&scope_primary_align.find(u)];
                        if pos_in_row == 0 && class_size == 1 && !has_same_rank_primary_order {
                            rules.push(LinearRule::diff(
                                VarRef::Node(u, primary_lo),
                                lo_var,
                                RuleOp::Eq,
                                0.0,
                                STRENGTH_SEED_ALIGN,
                            ));
                        }
                    }
                }
                rules.push(LinearRule::diff(
                    hi_var,
                    lo_var,
                    RuleOp::Eq,
                    0.0,
                    STRENGTH_BBOX_TIGHT,
                ));
                (lo_var, hi_var)
            };

            // Within each perpendicular-aligned row, separate members along the primary axis.
            for row in &perp_rows {
                if row.len() < 2 {
                    continue;
                }
                let mut active_row_preds: Vec<usize> = Vec::new();
                for &curr in row {
                    if let Some(&prev) = active_row_preds.last() {
                        let skip_pair = direct_dir_pairs.contains(&ordered_pair(prev, curr))
                            || scope_primary_lt[curr].contains(&prev)
                            || scope_primary_align.find(prev) == scope_primary_align.find(curr);
                        if skip_pair {
                            active_row_preds.push(curr);
                        } else {
                            rules.push(LinearRule::diff(
                                VarRef::Node(curr, primary_lo),
                                VarRef::Node(prev, primary_hi),
                                RuleOp::Ge,
                                seed.node_gap,
                                STRENGTH_SEED_SEP,
                            ));
                            rules.push(LinearRule::diff(
                                VarRef::Node(curr, primary_lo),
                                VarRef::Node(prev, primary_hi),
                                RuleOp::Eq,
                                seed.node_gap,
                                STRENGTH_SEED_EXACT,
                            ));
                            x_edges.push((curr, prev));
                            y_edges.push((curr, prev));
                            for &earlier in &active_row_preds[..active_row_preds.len() - 1] {
                                if !direct_dir_pairs.contains(&ordered_pair(earlier, curr))
                                    && !scope_primary_lt[curr].contains(&earlier)
                                    && scope_primary_align.find(earlier)
                                        != scope_primary_align.find(curr)
                                {
                                    rules.push(LinearRule::diff(
                                        VarRef::Node(curr, primary_lo),
                                        VarRef::Node(earlier, primary_hi),
                                        RuleOp::Ge,
                                        seed.node_gap,
                                        STRENGTH_SEED_SEP,
                                    ));
                                    x_edges.push((curr, earlier));
                                    y_edges.push((curr, earlier));
                                }
                            }
                            active_row_preds.clear();
                            active_row_preds.push(curr);
                        }
                    } else {
                        active_row_preds.push(curr);
                    }
                }
            }

            // Across consecutive perpendicular rows, separate along the perpendicular axis.
            let mut active_preds: Vec<usize> = Vec::new();
            for row in &perp_rows {
                if active_preds.is_empty() {
                    active_preds = row.clone();
                    continue;
                }
                let mut emitted_exact = false;
                let mut retained_preds: Vec<usize> = Vec::new();
                for &prev in active_preds.iter().rev() {
                    let mut skipped_any = false;
                    for &curr in row {
                        let skip_pair = direct_dir_pairs.contains(&ordered_pair(prev, curr))
                            || scope_perp_lt[curr].contains(&prev);
                        if skip_pair {
                            skipped_any = true;
                        } else {
                            rules.push(LinearRule::diff(
                                VarRef::Node(curr, perp_lo),
                                VarRef::Node(prev, perp_hi),
                                RuleOp::Ge,
                                seed.node_gap,
                                STRENGTH_SEED_SEP,
                            ));
                            if !emitted_exact && curr == row[0] {
                                rules.push(LinearRule::diff(
                                    VarRef::Node(curr, perp_lo),
                                    VarRef::Node(prev, perp_hi),
                                    RuleOp::Eq,
                                    seed.node_gap,
                                    STRENGTH_SEED_EXACT,
                                ));
                                emitted_exact = true;
                            }
                            x_edges.push((curr, prev));
                            y_edges.push((curr, prev));
                        }
                    }
                    if skipped_any {
                        retained_preds.push(prev);
                    }
                }
                retained_preds.reverse();
                retained_preds.extend(row.iter().copied());
                active_preds = retained_preds;
            }

            rank_entries.push((rank_min, rank_max, perp_rows[0][0]));
        }

        // Consecutive rank separation along the primary axis + soft perpendicular alignment.
        for win in rank_entries.windows(2) {
            let (_prev_min, prev_max, prev_first) = win[0];
            let (curr_min, _curr_max, curr_first) = win[1];
            rules.push(LinearRule::diff(
                curr_min,
                prev_max,
                RuleOp::Ge,
                seed.rank_gap,
                STRENGTH_SEED_SEP,
            ));
            rules.push(LinearRule::diff(
                curr_min,
                prev_max,
                RuleOp::Eq,
                seed.rank_gap,
                STRENGTH_SEED_EXACT,
            ));
            if !has_perp_pos[curr_first] {
                rules.push(LinearRule::diff(
                    VarRef::Node(curr_first, perp_lo),
                    VarRef::Node(prev_first, perp_lo),
                    RuleOp::Eq,
                    0.0,
                    STRENGTH_PERP_ALIGN,
                ));
            }
            x_edges.push((curr_first, prev_first));
            y_edges.push((curr_first, prev_first));
        }
    }
}

/// Collects `root` and all descendants reachable by following `side`-children
/// in `dir_children`, using bounded cycle-safe BFS and stopping before entering
/// any node in `excluded`. Returns each visited node paired with its BFS depth.
fn directional_descendants(
    root: usize,
    side: PeerSide,
    dir_children: &BTreeMap<(usize, PeerSide), Vec<usize>>,
    excluded: &BTreeSet<usize>,
) -> BTreeMap<usize, usize> {
    let mut visited: BTreeMap<usize, usize> = BTreeMap::new();
    if excluded.contains(&root) {
        return visited;
    }
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    visited.insert(root, 0);
    queue.push_back((root, 0));

    while let Some((curr, depth)) = queue.pop_front() {
        if let Some(children) = dir_children.get(&(curr, side)) {
            for &child in children {
                if excluded.contains(&child) || visited.contains_key(&child) {
                    continue;
                }
                visited.insert(child, depth + 1);
                queue.push_back((child, depth + 1));
            }
        }
    }

    visited
}

/// Emits directional stagger rules placing `curr` past `prev` along `side`.
fn push_directional_stagger(
    prev: usize,
    curr: usize,
    side: PeerSide,
    gap: f64,
    include_exact: bool,
    rules: &mut Vec<LinearRule>,
) {
    let (a, b) = match side {
        PeerSide::South => (
            VarRef::Node(curr, VarAxis::Top),
            VarRef::Node(prev, VarAxis::Bottom),
        ),
        PeerSide::North => (
            VarRef::Node(prev, VarAxis::Top),
            VarRef::Node(curr, VarAxis::Bottom),
        ),
        PeerSide::East => (
            VarRef::Node(curr, VarAxis::Left),
            VarRef::Node(prev, VarAxis::Right),
        ),
        PeerSide::West => (
            VarRef::Node(prev, VarAxis::Left),
            VarRef::Node(curr, VarAxis::Right),
        ),
    };
    rules.push(LinearRule::diff(
        a,
        b,
        RuleOp::Ge,
        gap,
        STRENGTH_STAGGER_MIN,
    ));
    if include_exact {
        rules.push(LinearRule::diff(
            a,
            b,
            RuleOp::Eq,
            gap,
            STRENGTH_STAGGER_EXACT,
        ));
    }
}

/// Walks up `effective_parent` from `node` to find the immediate child of `target_parent`, if any.
fn ancestor_under(
    mut node: usize,
    target_parent: Option<usize>,
    effective_parent: &[Option<usize>],
) -> Option<usize> {
    let limit = effective_parent.len();
    for _ in 0..=limit {
        let p = effective_parent[node];
        if p == target_parent {
            return Some(node);
        }
        let parent_idx = p?;
        node = parent_idx;
    }
    None
}

/// Partitions `members` by `uf` root while preserving declaration order of first appearance.
fn partition_by_uf(members: &[usize], uf: &mut UnionFind) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = Vec::new();
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &m in members {
        let root = uf.find(m);
        if !groups.contains_key(&root) {
            order.push(root);
        }
        groups.entry(root).or_default().push(m);
    }
    order
        .into_iter()
        .filter_map(|root| groups.remove(&root))
        .collect()
}

/// Staggers disjoint horizontal groups left-to-right with `gap`, optionally aligning group tops.
fn stagger_horizontal_groups(
    groups: &[Vec<usize>],
    gap: f64,
    align_tops: bool,
    rules: &mut Vec<LinearRule>,
    aux_count: &mut usize,
) {
    let mut group_bounds: Vec<(VarRef, VarRef, Option<VarRef>)> = Vec::with_capacity(groups.len());

    for members in groups {
        if members.len() == 1 {
            let u = members[0];
            group_bounds.push((
                VarRef::Node(u, VarAxis::Left),
                VarRef::Node(u, VarAxis::Right),
                align_tops.then_some(VarRef::Node(u, VarAxis::Top)),
            ));
        } else {
            let l_var = VarRef::Aux(*aux_count);
            *aux_count += 1;
            let r_var = VarRef::Aux(*aux_count);
            *aux_count += 1;
            for &u in members {
                rules.push(LinearRule::diff(
                    l_var,
                    VarRef::Node(u, VarAxis::Left),
                    RuleOp::Le,
                    0.0,
                    STRENGTH_BBOX_BOUND,
                ));
                rules.push(LinearRule::diff(
                    r_var,
                    VarRef::Node(u, VarAxis::Right),
                    RuleOp::Ge,
                    0.0,
                    STRENGTH_BBOX_BOUND,
                ));
            }
            rules.push(LinearRule::diff(
                r_var,
                l_var,
                RuleOp::Eq,
                0.0,
                STRENGTH_BBOX_TIGHT,
            ));

            let t_var_opt = if align_tops {
                let t_var = VarRef::Aux(*aux_count);
                *aux_count += 1;
                let b_var = VarRef::Aux(*aux_count);
                *aux_count += 1;
                for &u in members {
                    rules.push(LinearRule::diff(
                        t_var,
                        VarRef::Node(u, VarAxis::Top),
                        RuleOp::Le,
                        0.0,
                        STRENGTH_BBOX_BOUND,
                    ));
                    rules.push(LinearRule::diff(
                        b_var,
                        VarRef::Node(u, VarAxis::Bottom),
                        RuleOp::Ge,
                        0.0,
                        STRENGTH_BBOX_BOUND,
                    ));
                }
                rules.push(LinearRule::diff(
                    b_var,
                    t_var,
                    RuleOp::Eq,
                    0.0,
                    STRENGTH_BBOX_TIGHT,
                ));
                Some(t_var)
            } else {
                None
            };

            group_bounds.push((l_var, r_var, t_var_opt));
        }
    }

    for pair in group_bounds.windows(2) {
        let (_prev_l, prev_r, prev_t) = pair[0];
        let (curr_l, _curr_r, curr_t) = pair[1];
        rules.push(LinearRule::diff(
            curr_l,
            prev_r,
            RuleOp::Ge,
            gap,
            STRENGTH_STAGGER_MIN,
        ));
        rules.push(LinearRule::diff(
            curr_l,
            prev_r,
            RuleOp::Eq,
            gap,
            STRENGTH_STAGGER_EXACT,
        ));
        if let (Some(ct), Some(pt)) = (curr_t, prev_t) {
            rules.push(LinearRule::diff(
                ct,
                pt,
                RuleOp::Eq,
                0.0,
                STRENGTH_PERP_ALIGN,
            ));
        }
    }
}

/// Staggers disjoint vertical groups top-to-bottom with `gap`.
fn stagger_vertical_groups(
    groups: &[Vec<usize>],
    gap: f64,
    rules: &mut Vec<LinearRule>,
    aux_count: &mut usize,
) {
    let mut group_bounds: Vec<(VarRef, VarRef)> = Vec::with_capacity(groups.len());

    for members in groups {
        if members.len() == 1 {
            let u = members[0];
            group_bounds.push((
                VarRef::Node(u, VarAxis::Top),
                VarRef::Node(u, VarAxis::Bottom),
            ));
        } else {
            let t_var = VarRef::Aux(*aux_count);
            *aux_count += 1;
            let b_var = VarRef::Aux(*aux_count);
            *aux_count += 1;
            for &u in members {
                rules.push(LinearRule::diff(
                    t_var,
                    VarRef::Node(u, VarAxis::Top),
                    RuleOp::Le,
                    0.0,
                    STRENGTH_BBOX_BOUND,
                ));
                rules.push(LinearRule::diff(
                    b_var,
                    VarRef::Node(u, VarAxis::Bottom),
                    RuleOp::Ge,
                    0.0,
                    STRENGTH_BBOX_BOUND,
                ));
            }
            rules.push(LinearRule::diff(
                b_var,
                t_var,
                RuleOp::Eq,
                0.0,
                STRENGTH_BBOX_TIGHT,
            ));
            group_bounds.push((t_var, b_var));
        }
    }

    for pair in group_bounds.windows(2) {
        let (_prev_t, prev_b) = pair[0];
        let (curr_t, _curr_b) = pair[1];
        rules.push(LinearRule::diff(
            curr_t,
            prev_b,
            RuleOp::Ge,
            gap,
            STRENGTH_STAGGER_MIN,
        ));
        rules.push(LinearRule::diff(
            curr_t,
            prev_b,
            RuleOp::Eq,
            gap,
            STRENGTH_STAGGER_EXACT,
        ));
    }
}

#[cfg(test)]
mod tests {
    use sculta_scene2d::SourceSpan;

    use super::{
        ConstraintKind, FlushSide, OverflowAxis, SolverConstraint, SolverError, SolverInput,
        SolverNodeSpec, solve_layout,
    };

    const EPS: f64 = 1e-6;

    fn prov(line: u32) -> sculta_scene2d::SourceProvenance {
        sculta_scene2d::SourceProvenance {
            span: SourceSpan {
                line,
                col: 1,
                byte_start: (line as usize).saturating_sub(1) * 20,
                byte_end: (line as usize) * 20,
            },
            instance_path: None,
            statement: None,
        }
    }

    fn node(id: &str, min_w: f64, min_h: f64, line: u32) -> SolverNodeSpec {
        SolverNodeSpec {
            id: id.to_owned(),
            is_container: false,
            min_w,
            min_h,
            header_reserve: 0.0,
            fixed_w: None,
            fixed_h: None,
            pad: 0.0,
            parent_id: None,
            provenance: prov(line),
        }
    }

    fn container(
        id: &str,
        min_w: f64,
        min_h: f64,
        header_reserve: f64,
        pad: f64,
        line: u32,
    ) -> SolverNodeSpec {
        SolverNodeSpec {
            id: id.to_owned(),
            is_container: true,
            min_w,
            min_h,
            header_reserve,
            fixed_w: None,
            fixed_h: None,
            pad,
            parent_id: None,
            provenance: prov(line),
        }
    }

    fn constraint(node_id: &str, kind: ConstraintKind, desc: &str, line: u32) -> SolverConstraint {
        SolverConstraint {
            node_id: node_id.to_owned(),
            kind,
            description: desc.to_owned(),
            provenance: prov(line),
        }
    }

    fn approx_eq(a: f64, b: f64) -> bool {
        (a - b).abs() <= EPS
    }

    fn rects_overlap(a: sculta_core::lint::Rect2D, b: sculta_core::lint::Rect2D) -> bool {
        a.x0 < b.x1 - EPS && a.x1 > b.x0 + EPS && a.y0 < b.y1 - EPS && a.y1 > b.y0 + EPS
    }

    #[test]
    fn empty_input_returns_default_or_explicit_canvas() {
        let default_res = solve_layout(&SolverInput {
            nodes: vec![],
            constraints: vec![],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 24.0,
            default_gap: 32.0,
        })
        .expect("empty layout should succeed");
        assert!(default_res.rects.is_empty());
        assert!(default_res.overflows.is_empty());
        assert!(approx_eq(default_res.width, 320.0));
        assert!(approx_eq(default_res.height, 180.0));

        let explicit_res = solve_layout(&SolverInput {
            nodes: vec![],
            constraints: vec![],
            canvas_w: Some(640.0),
            canvas_h: Some(480.0),
            canvas_pad: 16.0,
            default_gap: 20.0,
        })
        .expect("empty layout with explicit canvas should succeed");
        assert!(approx_eq(explicit_res.width, 640.0));
        assert!(approx_eq(explicit_res.height, 480.0));
    }

    #[test]
    fn horizontal_chain_and_vertical_stack() {
        // Horizontal chain: a -> b -> c with east_of + align_y
        let h_layout = solve_layout(&SolverInput {
            nodes: vec![
                node("a", 100.0, 40.0, 1),
                node("b", 120.0, 60.0, 2),
                node("c", 80.0, 40.0, 3),
            ],
            constraints: vec![
                constraint(
                    "b",
                    ConstraintKind::EastOf {
                        target: String::from("a"),
                        gap: 30.0,
                        flush: false,
                    },
                    "b east_of a",
                    2,
                ),
                constraint(
                    "b",
                    ConstraintKind::AlignY {
                        target: String::from("a"),
                    },
                    "b align_y a",
                    2,
                ),
                constraint(
                    "c",
                    ConstraintKind::EastOf {
                        target: String::from("b"),
                        gap: 40.0,
                        flush: false,
                    },
                    "c east_of b",
                    3,
                ),
                constraint(
                    "c",
                    ConstraintKind::AlignY {
                        target: String::from("b"),
                    },
                    "c align_y b",
                    3,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 20.0,
            default_gap: 24.0,
        })
        .expect("horizontal chain should solve");

        let ra = h_layout.rects["a"];
        let rb = h_layout.rects["b"];
        let rc = h_layout.rects["c"];
        assert!(approx_eq(ra.x0, 20.0));
        assert!(approx_eq(ra.x1 - ra.x0, 100.0));
        assert!(approx_eq(rb.x0 - ra.x1, 30.0));
        assert!(approx_eq(rc.x0 - rb.x1, 40.0));
        assert!(approx_eq((ra.y0 + ra.y1) * 0.5, (rb.y0 + rb.y1) * 0.5));
        assert!(approx_eq((rb.y0 + rb.y1) * 0.5, (rc.y0 + rc.y1) * 0.5));
        assert!(approx_eq(
            h_layout.width,
            100.0 + 30.0 + 120.0 + 40.0 + 80.0 + 40.0
        ));
        assert!(approx_eq(h_layout.height, 60.0 + 40.0));

        // Vertical stack: a -> b -> c with south_of + align_x
        let v_layout = solve_layout(&SolverInput {
            nodes: vec![
                node("a", 100.0, 40.0, 1),
                node("b", 160.0, 50.0, 2),
                node("c", 80.0, 30.0, 3),
            ],
            constraints: vec![
                constraint(
                    "b",
                    ConstraintKind::SouthOf {
                        target: String::from("a"),
                        gap: 25.0,
                        flush: false,
                    },
                    "b south_of a",
                    2,
                ),
                constraint(
                    "b",
                    ConstraintKind::AlignX {
                        target: String::from("a"),
                    },
                    "b align_x a",
                    2,
                ),
                constraint(
                    "c",
                    ConstraintKind::SouthOf {
                        target: String::from("b"),
                        gap: 35.0,
                        flush: false,
                    },
                    "c south_of b",
                    3,
                ),
                constraint(
                    "c",
                    ConstraintKind::AlignX {
                        target: String::from("b"),
                    },
                    "c align_x b",
                    3,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 15.0,
            default_gap: 20.0,
        })
        .expect("vertical stack should solve");

        let va = v_layout.rects["a"];
        let vb = v_layout.rects["b"];
        let vc = v_layout.rects["c"];
        assert!(approx_eq(vb.y0 - va.y1, 25.0));
        assert!(approx_eq(vc.y0 - vb.y1, 35.0));
        assert!(approx_eq((va.x0 + va.x1) * 0.5, (vb.x0 + vb.x1) * 0.5));
        assert!(approx_eq((vb.x0 + vb.x1) * 0.5, (vc.x0 + vc.x1) * 0.5));
        assert!(approx_eq(v_layout.width, 160.0 + 30.0));
        assert!(approx_eq(
            v_layout.height,
            40.0 + 25.0 + 50.0 + 35.0 + 30.0 + 30.0
        ));
    }

    #[test]
    fn all_six_alignments_are_exact_and_non_overlapping() {
        let layout = solve_layout(&SolverInput {
            nodes: vec![
                node("ref_h", 140.0, 50.0, 1),
                node("cx", 80.0, 30.0, 2),
                node("al", 60.0, 30.0, 3),
                node("ar", 90.0, 30.0, 4),
                node("ref_v", 70.0, 120.0, 5),
                node("cy", 70.0, 40.0, 6),
                node("at", 70.0, 30.0, 7),
                node("ab", 70.0, 35.0, 8),
            ],
            constraints: vec![
                constraint(
                    "cx",
                    ConstraintKind::AlignX {
                        target: String::from("ref_h"),
                    },
                    "cx align_x ref_h",
                    2,
                ),
                constraint(
                    "al",
                    ConstraintKind::AlignLeft {
                        target: String::from("ref_h"),
                    },
                    "al align_left ref_h",
                    3,
                ),
                constraint(
                    "ar",
                    ConstraintKind::AlignRight {
                        target: String::from("ref_h"),
                    },
                    "ar align_right ref_h",
                    4,
                ),
                constraint(
                    "cy",
                    ConstraintKind::AlignY {
                        target: String::from("ref_v"),
                    },
                    "cy align_y ref_v",
                    6,
                ),
                constraint(
                    "at",
                    ConstraintKind::AlignTop {
                        target: String::from("ref_v"),
                    },
                    "at align_top ref_v",
                    7,
                ),
                constraint(
                    "ab",
                    ConstraintKind::AlignBottom {
                        target: String::from("ref_v"),
                    },
                    "ab align_bottom ref_v",
                    8,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 10.0,
            default_gap: 20.0,
        })
        .expect("all six alignments should solve");

        let ref_h = layout.rects["ref_h"];
        let cx = layout.rects["cx"];
        let al = layout.rects["al"];
        let ar = layout.rects["ar"];
        assert!(approx_eq(cx.x0 + cx.x1, ref_h.x0 + ref_h.x1));
        assert!(approx_eq(al.x0, ref_h.x0));
        assert!(approx_eq(ar.x1, ref_h.x1));

        let ref_v = layout.rects["ref_v"];
        let cy = layout.rects["cy"];
        let at = layout.rects["at"];
        let ab = layout.rects["ab"];
        assert!(approx_eq(cy.y0 + cy.y1, ref_v.y0 + ref_v.y1));
        assert!(approx_eq(at.y0, ref_v.y0));
        assert!(approx_eq(ab.y1, ref_v.y1));

        let all_rects: Vec<_> = layout.rects.values().copied().collect();
        for i in 0..all_rects.len() {
            for j in (i + 1)..all_rects.len() {
                assert!(
                    !rects_overlap(all_rects[i], all_rects[j]),
                    "aligned peers must not overlap: {:?} vs {:?}",
                    all_rects[i],
                    all_rects[j]
                );
            }
        }
    }

    #[test]
    fn flush_on_all_four_sides_and_directional_flush_flag() {
        let layout = solve_layout(&SolverInput {
            nodes: vec![
                node("center", 100.0, 60.0, 1),
                node("e", 50.0, 40.0, 2),
                node("w", 50.0, 40.0, 3),
                node("n", 60.0, 30.0, 4),
                node("s", 60.0, 30.0, 5),
                node("e2", 40.0, 40.0, 6),
                node("w2", 40.0, 40.0, 7),
                node("n2", 50.0, 25.0, 8),
                node("s2", 50.0, 25.0, 9),
            ],
            constraints: vec![
                constraint(
                    "e",
                    ConstraintKind::Flush {
                        target: String::from("center"),
                        side: FlushSide::East,
                    },
                    "e flush east",
                    2,
                ),
                constraint(
                    "w",
                    ConstraintKind::Flush {
                        target: String::from("center"),
                        side: FlushSide::West,
                    },
                    "w flush west",
                    3,
                ),
                constraint(
                    "n",
                    ConstraintKind::Flush {
                        target: String::from("center"),
                        side: FlushSide::North,
                    },
                    "n flush north",
                    4,
                ),
                constraint(
                    "s",
                    ConstraintKind::Flush {
                        target: String::from("center"),
                        side: FlushSide::South,
                    },
                    "s flush south",
                    5,
                ),
                constraint(
                    "e2",
                    ConstraintKind::EastOf {
                        target: String::from("e"),
                        gap: 99.0,
                        flush: true,
                    },
                    "e2 east_of flush",
                    6,
                ),
                constraint(
                    "w2",
                    ConstraintKind::WestOf {
                        target: String::from("w"),
                        gap: 99.0,
                        flush: true,
                    },
                    "w2 west_of flush",
                    7,
                ),
                constraint(
                    "n2",
                    ConstraintKind::NorthOf {
                        target: String::from("n"),
                        gap: 99.0,
                        flush: true,
                    },
                    "n2 north_of flush",
                    8,
                ),
                constraint(
                    "s2",
                    ConstraintKind::SouthOf {
                        target: String::from("s"),
                        gap: 99.0,
                        flush: true,
                    },
                    "s2 south_of flush",
                    9,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 10.0,
            default_gap: 20.0,
        })
        .expect("four-side flush layout should solve");

        let c = layout.rects["center"];
        let e = layout.rects["e"];
        let w = layout.rects["w"];
        let n = layout.rects["n"];
        let s = layout.rects["s"];
        assert!(approx_eq(e.x0, c.x1));
        assert!(approx_eq(w.x1, c.x0));
        assert!(approx_eq(n.y1, c.y0));
        assert!(approx_eq(s.y0, c.y1));

        assert!(approx_eq(layout.rects["e2"].x0, e.x1));
        assert!(approx_eq(layout.rects["w2"].x1, w.x0));
        assert!(approx_eq(layout.rects["n2"].y1, n.y0));
        assert!(approx_eq(layout.rects["s2"].y0, s.y1));
    }

    #[test]
    fn container_shrink_wrap_with_header_reserve_and_nesting() {
        let mut inner = container("inner", 60.0, 40.0, 24.0, 12.0, 2);
        inner.parent_id = Some(String::from("outer"));

        let mut a = node("a", 100.0, 50.0, 3);
        a.parent_id = Some(String::from("inner"));

        let mut b = node("b", 80.0, 40.0, 4);
        b.parent_id = Some(String::from("inner"));

        let layout = solve_layout(&SolverInput {
            nodes: vec![container("outer", 80.0, 60.0, 30.0, 16.0, 1), inner, a, b],
            constraints: vec![constraint(
                "b",
                ConstraintKind::EastOf {
                    target: String::from("a"),
                    gap: 20.0,
                    flush: false,
                },
                "b east_of a",
                4,
            )],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 10.0,
            default_gap: 20.0,
        })
        .expect("nested containers should shrink-wrap cleanly");

        let ro = layout.rects["outer"];
        let ri = layout.rects["inner"];
        let ra = layout.rects["a"];
        let rb = layout.rects["b"];

        // Children inside inner with exact gap & padding.
        assert!(approx_eq(rb.x0 - ra.x1, 20.0));
        assert!(approx_eq(ra.x0 - ri.x0, 12.0));
        assert!(approx_eq(ri.x1 - rb.x1, 12.0));
        assert!(approx_eq(ra.y0 - ri.y0, 24.0 + 12.0));
        assert!(approx_eq(ri.y1 - ra.y1, 12.0));

        // Inner exact shrink-wrapped size: w = 100 + 20 + 80 + 2*12 = 224, h = 50 + 24 + 2*12 = 98.
        assert!(approx_eq(ri.x1 - ri.x0, 224.0));
        assert!(approx_eq(ri.y1 - ri.y0, 98.0));

        // Outer exact shrink-wrapped size around inner: w = 224 + 2*16 = 256, h = 98 + 30 + 2*16 = 160.
        assert!(approx_eq(ri.x0 - ro.x0, 16.0));
        assert!(approx_eq(ro.x1 - ri.x1, 16.0));
        assert!(approx_eq(ri.y0 - ro.y0, 30.0 + 16.0));
        assert!(approx_eq(ro.y1 - ri.y1, 16.0));
        assert!(approx_eq(ro.x1 - ro.x0, 256.0));
        assert!(approx_eq(ro.y1 - ro.y0, 160.0));
    }

    #[test]
    fn unconstrained_siblings_stagger_with_zero_overlap() {
        let mut c1 = node("c1", 90.0, 40.0, 2);
        c1.parent_id = Some(String::from("zone"));
        let mut c2 = node("c2", 110.0, 45.0, 3);
        c2.parent_id = Some(String::from("zone"));
        let mut c3 = node("c3", 80.0, 35.0, 4);
        c3.parent_id = Some(String::from("zone"));

        let layout = solve_layout(&SolverInput {
            nodes: vec![
                container("zone", 80.0, 60.0, 24.0, 12.0, 1),
                c1,
                c2,
                c3,
                node("free1", 100.0, 40.0, 5),
                node("free2", 100.0, 40.0, 6),
            ],
            constraints: vec![],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 24.0,
        })
        .expect("unconstrained siblings should stagger cleanly");

        let rz = layout.rects["zone"];
        let rc1 = layout.rects["c1"];
        let rc2 = layout.rects["c2"];
        let rc3 = layout.rects["c3"];
        let rf1 = layout.rects["free1"];
        let rf2 = layout.rects["free2"];

        assert!(approx_eq(rc2.x0 - rc1.x1, 24.0));
        assert!(approx_eq(rc3.x0 - rc2.x1, 24.0));
        assert!(approx_eq(rc1.y0, rc2.y0));
        assert!(approx_eq(rc2.y0, rc3.y0));
        assert!(rc1.x0 >= rz.x0 + 12.0 - EPS);
        assert!(rc3.x1 <= rz.x1 - 12.0 + EPS);
        assert!(approx_eq(rf1.x0 - rz.x1, 24.0));
        assert!(approx_eq(rf2.x0 - rf1.x1, 24.0));

        for pair in [
            (rc1, rc2),
            (rc2, rc3),
            (rc1, rc3),
            (rz, rf1),
            (rz, rf2),
            (rf1, rf2),
        ] {
            assert!(!rects_overlap(pair.0, pair.1));
        }
    }

    #[test]
    fn mus_bidirectional_east_of_cycle_ignores_distractors() {
        let err = solve_layout(&SolverInput {
            nodes: vec![
                node("d1", 100.0, 40.0, 1),
                node("d2", 100.0, 40.0, 2),
                node("a", 100.0, 40.0, 10),
                node("b", 100.0, 40.0, 11),
                node("d3", 100.0, 40.0, 20),
                node("d4", 100.0, 40.0, 21),
                node("d5", 100.0, 40.0, 22),
            ],
            constraints: vec![
                constraint(
                    "d2",
                    ConstraintKind::EastOf {
                        target: String::from("d1"),
                        gap: 20.0,
                        flush: false,
                    },
                    "d2 east_of d1",
                    3,
                ),
                constraint(
                    "a",
                    ConstraintKind::EastOf {
                        target: String::from("b"),
                        gap: 20.0,
                        flush: false,
                    },
                    "a east_of b",
                    12,
                ),
                constraint(
                    "d4",
                    ConstraintKind::SouthOf {
                        target: String::from("d3"),
                        gap: 20.0,
                        flush: false,
                    },
                    "d4 south_of d3",
                    23,
                ),
                constraint(
                    "b",
                    ConstraintKind::EastOf {
                        target: String::from("a"),
                        gap: 20.0,
                        flush: false,
                    },
                    "b east_of a",
                    13,
                ),
                constraint(
                    "d5",
                    ConstraintKind::AlignY {
                        target: String::from("d4"),
                    },
                    "d5 align_y d4",
                    24,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 24.0,
        })
        .expect_err("bidirectional cycle must be overconstrained");

        match err {
            SolverError::Overconstrained { conflicts } => {
                assert_eq!(
                    conflicts.len(),
                    2,
                    "expected exact 2-line MUS, got {conflicts:?}"
                );
                let lines: Vec<u32> = conflicts.iter().map(|c| c.provenance.span.line).collect();
                assert_eq!(lines, vec![12, 13]);
            }
            other => panic!("expected Overconstrained, got {other:?}"),
        }
    }

    #[test]
    fn mus_fixed_widths_plus_align_left_and_right_ignores_distractors() {
        let mut a = node("a", 80.0, 40.0, 5);
        a.fixed_w = Some(100.0);
        let mut b = node("b", 80.0, 40.0, 6);
        b.fixed_w = Some(200.0);
        let mut d1 = node("d1", 80.0, 40.0, 1);
        d1.fixed_w = Some(150.0);

        let err = solve_layout(&SolverInput {
            nodes: vec![
                d1,
                node("d2", 80.0, 40.0, 2),
                a,
                b,
                node("d3", 90.0, 40.0, 30),
            ],
            constraints: vec![
                constraint(
                    "d2",
                    ConstraintKind::EastOf {
                        target: String::from("d1"),
                        gap: 20.0,
                        flush: false,
                    },
                    "d2 east_of d1",
                    3,
                ),
                constraint(
                    "a",
                    ConstraintKind::AlignLeft {
                        target: String::from("b"),
                    },
                    "a align_left b",
                    10,
                ),
                constraint(
                    "a",
                    ConstraintKind::AlignRight {
                        target: String::from("b"),
                    },
                    "a align_right b",
                    11,
                ),
                constraint(
                    "d3",
                    ConstraintKind::SouthOf {
                        target: String::from("d1"),
                        gap: 20.0,
                        flush: false,
                    },
                    "d3 south_of d1",
                    31,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 24.0,
        })
        .expect_err("conflicting fixed widths with align_left/right must be overconstrained");

        match err {
            SolverError::Overconstrained { conflicts } => {
                assert_eq!(
                    conflicts.len(),
                    4,
                    "expected exact 4-item MUS, got {conflicts:?}"
                );
                let lines: Vec<u32> = conflicts.iter().map(|c| c.provenance.span.line).collect();
                assert_eq!(lines, vec![5, 6, 10, 11]);
            }
            other => panic!("expected Overconstrained, got {other:?}"),
        }
    }

    #[test]
    fn mus_container_fixed_width_smaller_than_child_fixed_width_ignores_distractors() {
        let mut z = container("z", 60.0, 60.0, 20.0, 10.0, 4);
        z.fixed_w = Some(80.0);

        let mut a = node("a", 60.0, 40.0, 7);
        a.fixed_w = Some(120.0);

        let err = solve_layout(&SolverInput {
            nodes: vec![
                node("d1", 80.0, 40.0, 1),
                z,
                a,
                node("d2", 90.0, 40.0, 20),
                node("d3", 90.0, 40.0, 21),
            ],
            constraints: vec![
                constraint(
                    "d2",
                    ConstraintKind::EastOf {
                        target: String::from("d1"),
                        gap: 20.0,
                        flush: false,
                    },
                    "d2 east_of d1",
                    2,
                ),
                constraint(
                    "a",
                    ConstraintKind::Inside {
                        target: String::from("z"),
                        pad: 10.0,
                    },
                    "a inside z",
                    9,
                ),
                constraint(
                    "d3",
                    ConstraintKind::SouthOf {
                        target: String::from("d2"),
                        gap: 20.0,
                        flush: false,
                    },
                    "d3 south_of d2",
                    22,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 24.0,
        })
        .expect_err("container fixed width smaller than child fixed width must be overconstrained");

        match err {
            SolverError::Overconstrained { conflicts } => {
                assert_eq!(
                    conflicts.len(),
                    3,
                    "expected exact 3-item MUS, got {conflicts:?}"
                );
                let lines: Vec<u32> = conflicts.iter().map(|c| c.provenance.span.line).collect();
                assert_eq!(lines, vec![4, 7, 9]);
            }
            other => panic!("expected Overconstrained, got {other:?}"),
        }
    }

    #[test]
    fn mus_east_of_and_align_left_ignores_distractors() {
        let err = solve_layout(&SolverInput {
            nodes: vec![
                node("d1", 100.0, 40.0, 1),
                node("a", 100.0, 40.0, 8),
                node("b", 100.0, 40.0, 9),
                node("d2", 100.0, 40.0, 30),
            ],
            constraints: vec![
                constraint(
                    "d2",
                    ConstraintKind::SouthOf {
                        target: String::from("d1"),
                        gap: 30.0,
                        flush: false,
                    },
                    "d2 south_of d1",
                    2,
                ),
                constraint(
                    "a",
                    ConstraintKind::EastOf {
                        target: String::from("b"),
                        gap: 40.0,
                        flush: false,
                    },
                    "a east_of b",
                    14,
                ),
                constraint(
                    "a",
                    ConstraintKind::AlignLeft {
                        target: String::from("b"),
                    },
                    "a align_left b",
                    15,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 24.0,
        })
        .expect_err("east_of + align_left must be overconstrained");

        match err {
            SolverError::Overconstrained { conflicts } => {
                assert_eq!(
                    conflicts.len(),
                    2,
                    "expected exact 2-item MUS, got {conflicts:?}"
                );
                let lines: Vec<u32> = conflicts.iter().map(|c| c.provenance.span.line).collect();
                assert_eq!(lines, vec![14, 15]);
            }
            other => panic!("expected Overconstrained, got {other:?}"),
        }
    }

    #[test]
    fn overflow_hints_emitted_when_fixed_dims_smaller_than_min_bounds() {
        let mut a = node("a", 120.0, 60.0, 3);
        a.fixed_w = Some(80.0);
        a.fixed_h = Some(30.0);

        let layout = solve_layout(&SolverInput {
            nodes: vec![a],
            constraints: vec![],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 10.0,
            default_gap: 20.0,
        })
        .expect("under-sized fixed node should solve cleanly with overflow hints");

        let ra = layout.rects["a"];
        assert!(approx_eq(ra.x1 - ra.x0, 80.0));
        assert!(approx_eq(ra.y1 - ra.y0, 30.0));
        assert_eq!(layout.overflows.len(), 2);

        assert_eq!(layout.overflows[0].node_id, "a");
        assert_eq!(layout.overflows[0].axis, OverflowAxis::Width);
        assert!(approx_eq(layout.overflows[0].fixed, 80.0));
        assert!(approx_eq(layout.overflows[0].required_min, 120.0));
        assert_eq!(layout.overflows[0].provenance.span.line, 3);

        assert_eq!(layout.overflows[1].node_id, "a");
        assert_eq!(layout.overflows[1].axis, OverflowAxis::Height);
        assert!(approx_eq(layout.overflows[1].fixed, 30.0));
        assert!(approx_eq(layout.overflows[1].required_min, 60.0));
        assert_eq!(layout.overflows[1].provenance.span.line, 3);
    }

    #[test]
    fn duplicate_identical_constraints_do_not_trigger_unsat() {
        let layout = solve_layout(&SolverInput {
            nodes: vec![node("a", 100.0, 40.0, 1), node("b", 100.0, 40.0, 2)],
            constraints: vec![
                constraint(
                    "b",
                    ConstraintKind::EastOf {
                        target: String::from("a"),
                        gap: 30.0,
                        flush: false,
                    },
                    "b east_of a (1)",
                    3,
                ),
                constraint(
                    "b",
                    ConstraintKind::EastOf {
                        target: String::from("a"),
                        gap: 30.0,
                        flush: false,
                    },
                    "b east_of a (2)",
                    4,
                ),
                constraint(
                    "b",
                    ConstraintKind::AlignY {
                        target: String::from("a"),
                    },
                    "b align_y a (1)",
                    5,
                ),
                constraint(
                    "b",
                    ConstraintKind::AlignY {
                        target: String::from("a"),
                    },
                    "b align_y a (2)",
                    6,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 12.0,
            default_gap: 20.0,
        })
        .expect("duplicate identical constraints must remain SAT");

        let ra = layout.rects["a"];
        let rb = layout.rects["b"];
        assert!(approx_eq(rb.x0 - ra.x1, 30.0));
        assert!(approx_eq(ra.y0 + ra.y1, rb.y0 + rb.y1));
    }

    #[test]
    fn repeated_solves_are_bit_identical_and_invalid_inputs_rejected() {
        let mut c1 = node("c1", 90.0, 40.0, 2);
        c1.parent_id = Some(String::from("z"));
        let mut c2 = node("c2", 110.0, 50.0, 3);
        c2.parent_id = Some(String::from("z"));

        let problem = SolverInput {
            nodes: vec![
                container("z", 80.0, 60.0, 24.0, 12.0, 1),
                c1,
                c2,
                node("p", 100.0, 40.0, 4),
                node("q", 120.0, 45.0, 5),
            ],
            constraints: vec![
                constraint(
                    "c2",
                    ConstraintKind::EastOf {
                        target: String::from("c1"),
                        gap: 24.0,
                        flush: false,
                    },
                    "c2 east_of c1",
                    3,
                ),
                constraint(
                    "q",
                    ConstraintKind::SouthOf {
                        target: String::from("p"),
                        gap: 28.0,
                        flush: false,
                    },
                    "q south_of p",
                    5,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 24.0,
        };

        let baseline = solve_layout(&problem).expect("baseline solve must succeed");
        for _ in 0..16 {
            let run = solve_layout(&problem).expect("repeated solve must succeed");
            assert_eq!(run.width.to_bits(), baseline.width.to_bits());
            assert_eq!(run.height.to_bits(), baseline.height.to_bits());
            assert_eq!(run.rects.len(), baseline.rects.len());
            for (id, rect) in &baseline.rects {
                let r = run.rects[id];
                assert_eq!(r.x0.to_bits(), rect.x0.to_bits());
                assert_eq!(r.y0.to_bits(), rect.y0.to_bits());
                assert_eq!(r.x1.to_bits(), rect.x1.to_bits());
                assert_eq!(r.y1.to_bits(), rect.y1.to_bits());
            }
        }

        // Invalid: NaN min_w
        let mut nan_node = node("a", f64::NAN, 40.0, 1);
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![nan_node.clone()],
                constraints: vec![],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        // Invalid: negative gap
        nan_node.min_w = 80.0;
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![nan_node.clone(), node("b", 80.0, 40.0, 2)],
                constraints: vec![constraint(
                    "b",
                    ConstraintKind::EastOf {
                        target: String::from("a"),
                        gap: -5.0,
                        flush: false,
                    },
                    "negative gap",
                    2,
                )],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        // Invalid: unknown target ref
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![nan_node.clone()],
                constraints: vec![constraint(
                    "a",
                    ConstraintKind::AlignX {
                        target: String::from("missing"),
                    },
                    "unknown target",
                    2,
                )],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        // Invalid: self-target
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![nan_node],
                constraints: vec![constraint(
                    "a",
                    ConstraintKind::AlignX {
                        target: String::from("a"),
                    },
                    "self target",
                    2,
                )],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        // Invalid: duplicate node id
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![node("a", 80.0, 40.0, 1), node("a", 90.0, 40.0, 2)],
                constraints: vec![],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        // Invalid: empty node id, unknown parent_id, self parent_id, bad canvas/fixed/pad/node_id
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![node("", 80.0, 40.0, 1)],
                constraints: vec![],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        let mut bad_parent = node("a", 80.0, 40.0, 1);
        bad_parent.parent_id = Some(String::from("nope"));
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![bad_parent],
                constraints: vec![],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        let mut self_parent = node("a", 80.0, 40.0, 1);
        self_parent.parent_id = Some(String::from("a"));
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![self_parent],
                constraints: vec![],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![],
                constraints: vec![],
                canvas_w: Some(0.0),
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![node("a", 80.0, 40.0, 1)],
                constraints: vec![constraint(
                    "ghost",
                    ConstraintKind::AlignX {
                        target: String::from("a"),
                    },
                    "unknown node_id",
                    2,
                )],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 10.0,
                default_gap: 20.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));
    }

    #[test]
    fn shared_target_peers_and_disconnected_chains_stagger_cleanly() {
        let layout = solve_layout(&SolverInput {
            nodes: vec![
                node("root_h", 100.0, 50.0, 1),
                node("e1", 90.0, 40.0, 2),
                node("e2", 90.0, 40.0, 3),
                node("root_v", 100.0, 50.0, 4),
                node("s1", 80.0, 35.0, 5),
                node("s2", 80.0, 35.0, 6),
                node("c", 100.0, 40.0, 7),
                node("d", 70.0, 40.0, 8),
            ],
            constraints: vec![
                constraint(
                    "e1",
                    ConstraintKind::EastOf {
                        target: String::from("root_h"),
                        gap: 24.0,
                        flush: false,
                    },
                    "e1 east_of root_h",
                    2,
                ),
                constraint(
                    "e2",
                    ConstraintKind::EastOf {
                        target: String::from("root_h"),
                        gap: 24.0,
                        flush: false,
                    },
                    "e2 east_of root_h",
                    3,
                ),
                constraint(
                    "s1",
                    ConstraintKind::SouthOf {
                        target: String::from("root_v"),
                        gap: 24.0,
                        flush: false,
                    },
                    "s1 south_of root_v",
                    5,
                ),
                constraint(
                    "s2",
                    ConstraintKind::SouthOf {
                        target: String::from("root_v"),
                        gap: 24.0,
                        flush: false,
                    },
                    "s2 south_of root_v",
                    6,
                ),
                constraint(
                    "d",
                    ConstraintKind::WestOf {
                        target: String::from("c"),
                        gap: 20.0,
                        flush: false,
                    },
                    "d west_of c",
                    8,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 20.0,
        })
        .expect("peers and disconnected chains should solve without overlap");

        let r_root_h = layout.rects["root_h"];
        let r_e1 = layout.rects["e1"];
        let r_e2 = layout.rects["e2"];
        let r_root_v = layout.rects["root_v"];
        let r_s1 = layout.rects["s1"];
        let r_s2 = layout.rects["s2"];
        let r_c = layout.rects["c"];
        let r_d = layout.rects["d"];

        assert!(approx_eq(r_e1.y0, r_root_h.y0));
        assert!(approx_eq(r_e2.y0 - r_e1.y1, 20.0));
        assert!(approx_eq(r_s1.x0, r_root_v.x0));
        assert!(approx_eq(r_s2.x0 - r_s1.x1, 20.0));
        assert!(approx_eq(r_c.x0 - r_d.x1, 20.0));

        let all_rects: Vec<_> = layout.rects.values().copied().collect();
        for i in 0..all_rects.len() {
            for j in (i + 1)..all_rects.len() {
                assert!(
                    !rects_overlap(all_rects[i], all_rects[j]),
                    "unexpected overlap: {:?} vs {:?}",
                    all_rects[i],
                    all_rects[j]
                );
            }
        }
    }

    #[test]
    fn explicit_inside_deduplicates_lexical_parent_in_mus_and_display() {
        let mut z = container("z", 60.0, 60.0, 20.0, 10.0, 1);
        z.fixed_w = Some(80.0);

        let mut a = node("a", 60.0, 40.0, 2);
        a.fixed_w = Some(120.0);
        a.parent_id = Some(String::from("z"));

        let err = solve_layout(&SolverInput {
            nodes: vec![z, a],
            constraints: vec![constraint(
                "a",
                ConstraintKind::Inside {
                    target: String::from("z"),
                    pad: 10.0,
                },
                "explicit a inside z",
                3,
            )],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 12.0,
            default_gap: 20.0,
        })
        .expect_err("duplicate lexical + explicit containment should still produce 3-item MUS");

        let rendered = err.to_string();
        assert!(rendered.contains("overconstrained layout"));
        match err {
            SolverError::Overconstrained { conflicts } => {
                assert_eq!(conflicts.len(), 3);
                let lines: Vec<u32> = conflicts.iter().map(|c| c.provenance.span.line).collect();
                assert_eq!(lines, vec![1, 2, 3]);
            }
            other => panic!("expected Overconstrained, got {other:?}"),
        }
    }

    #[test]
    fn mus_scales_past_512_with_trailing_redundant_constraints_critic_p1_3() {
        let mut constraints = vec![
            constraint(
                "b",
                ConstraintKind::EastOf {
                    target: String::from("a"),
                    gap: 24.0,
                    flush: false,
                },
                "b east_of a",
                3,
            ),
            constraint(
                "b",
                ConstraintKind::WestOf {
                    target: String::from("a"),
                    gap: 24.0,
                    flush: false,
                },
                "b west_of a",
                4,
            ),
        ];
        for i in 0..511_u32 {
            constraints.push(constraint(
                "b",
                ConstraintKind::AlignY {
                    target: String::from("a"),
                },
                "b align_y a",
                5 + i,
            ));
        }

        let err = solve_layout(&SolverInput {
            nodes: vec![node("a", 80.0, 40.0, 1), node("b", 80.0, 40.0, 2)],
            constraints,
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 24.0,
        })
        .expect_err("east_of + west_of + 511 trailing align_y must be Overconstrained");

        match err {
            SolverError::Overconstrained { conflicts } => {
                assert_eq!(
                    conflicts.len(),
                    2,
                    "expected exact 2-line MUS, got {conflicts:?}"
                );
                let lines: Vec<u32> = conflicts.iter().map(|c| c.provenance.span.line).collect();
                assert_eq!(lines, vec![3, 4]);
            }
            other => panic!("expected Overconstrained, got {other:?}"),
        }
    }

    #[test]
    fn mus_scales_past_600_distinct_chain_groups_challenger_p3_1() {
        let chain_len = 601_usize;
        let mut nodes: Vec<SolverNodeSpec> = Vec::with_capacity(chain_len);
        for i in 0..chain_len {
            nodes.push(node(&format!("n{i}"), 60.0, 30.0, (i + 1) as u32));
        }
        let mut constraints: Vec<SolverConstraint> = Vec::with_capacity(602);
        for i in 1..chain_len {
            constraints.push(constraint(
                &format!("n{i}"),
                ConstraintKind::SouthOf {
                    target: format!("n{}", i - 1),
                    gap: 16.0,
                    flush: false,
                },
                &format!("n{i} south_of n{}", i - 1),
                1000 + i as u32,
            ));
        }
        constraints.push(constraint(
            "n1",
            ConstraintKind::EastOf {
                target: String::from("n0"),
                gap: 20.0,
                flush: false,
            },
            "n1 east_of n0",
            2001,
        ));
        constraints.push(constraint(
            "n1",
            ConstraintKind::WestOf {
                target: String::from("n0"),
                gap: 20.0,
                flush: false,
            },
            "n1 west_of n0",
            2002,
        ));

        let err = solve_layout(&SolverInput {
            nodes,
            constraints,
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 24.0,
        })
        .expect_err("600 south_of chain + east_of/west_of conflict must be Overconstrained");

        match err {
            SolverError::Overconstrained { conflicts } => {
                assert_eq!(
                    conflicts.len(),
                    2,
                    "expected exact 2-line MUS, got {conflicts:?}"
                );
                let lines: Vec<u32> = conflicts.iter().map(|c| c.provenance.span.line).collect();
                assert_eq!(lines, vec![2001, 2002]);
            }
            other => panic!("expected Overconstrained, got {other:?}"),
        }
    }

    #[test]
    fn inverse_direction_peers_stagger_without_overlap_critic_p2_4() {
        let input = SolverInput {
            nodes: vec![
                node("a", 48.0, 32.0, 1),
                node("b", 48.0, 32.0, 2),
                node("c", 48.0, 32.0, 3),
            ],
            constraints: vec![
                constraint(
                    "b",
                    ConstraintKind::EastOf {
                        target: String::from("a"),
                        gap: 32.0,
                        flush: false,
                    },
                    "b east_of a",
                    2,
                ),
                constraint(
                    "c",
                    ConstraintKind::WestOf {
                        target: String::from("b"),
                        gap: 32.0,
                        flush: false,
                    },
                    "c west_of b",
                    3,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 24.0,
            default_gap: 32.0,
        };

        let layout = solve_layout(&input).expect("inverse direction peers should solve");
        let ra = layout.rects["a"];
        let rb = layout.rects["b"];
        let rc = layout.rects["c"];

        assert!(rb.x0 >= ra.x1 + 32.0 - EPS);
        assert!(rb.x0 >= rc.x1 + 32.0 - EPS);
        assert!(!rects_overlap(ra, rb), "a overlaps b: {ra:?} vs {rb:?}");
        assert!(!rects_overlap(ra, rc), "a overlaps c: {ra:?} vs {rc:?}");
        assert!(!rects_overlap(rb, rc), "b overlaps c: {rb:?} vs {rc:?}");

        // Determinism check across repeated solves.
        let rerun = solve_layout(&input).expect("repeated solve should succeed");
        assert_eq!(layout, rerun);
    }

    #[test]
    fn aligned_peers_stagger_along_directional_axis_challenger_p2_2() {
        // Vertical stack: hub + 6 peers all south_of(hub) | align_x(hub)
        let mut v_nodes = vec![node("hub", 120.0, 44.0, 1)];
        let mut v_constraints = Vec::new();
        for i in 1..=6_u32 {
            let id = format!("item{i}");
            v_nodes.push(node(&id, 100.0, 36.0, i + 1));
            v_constraints.push(constraint(
                &id,
                ConstraintKind::SouthOf {
                    target: String::from("hub"),
                    gap: 24.0,
                    flush: false,
                },
                &format!("{id} south_of hub"),
                i + 1,
            ));
            v_constraints.push(constraint(
                &id,
                ConstraintKind::AlignX {
                    target: String::from("hub"),
                },
                &format!("{id} align_x hub"),
                i + 1,
            ));
        }

        let v_layout = solve_layout(&SolverInput {
            nodes: v_nodes,
            constraints: v_constraints,
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 20.0,
        })
        .expect("6 aligned south_of peers should solve");

        let hub_r = v_layout.rects["hub"];
        let hub_cx = (hub_r.x0 + hub_r.x1) * 0.5;
        let mut prev_bottom = hub_r.y1;
        for i in 1..=6 {
            let r = v_layout.rects[&format!("item{i}")];
            assert!(
                approx_eq((r.x0 + r.x1) * 0.5, hub_cx),
                "item{i} must stay center-aligned on hub"
            );
            assert!(
                r.y0 >= prev_bottom + 20.0 - EPS,
                "item{i} must stack cleanly below previous item"
            );
            prev_bottom = r.y1;
        }
        let v_all: Vec<_> = v_layout.rects.values().copied().collect();
        for i in 0..v_all.len() {
            for j in (i + 1)..v_all.len() {
                assert!(!rects_overlap(v_all[i], v_all[j]));
            }
        }

        // Horizontal row: hub + 4 peers all east_of(hub) | align_top(hub)
        let mut h_nodes = vec![node("hub", 100.0, 48.0, 1)];
        let mut h_constraints = Vec::new();
        for i in 1..=4_u32 {
            let id = format!("peer{i}");
            h_nodes.push(node(&id, 90.0, 40.0, i + 1));
            h_constraints.push(constraint(
                &id,
                ConstraintKind::EastOf {
                    target: String::from("hub"),
                    gap: 24.0,
                    flush: false,
                },
                &format!("{id} east_of hub"),
                i + 1,
            ));
            h_constraints.push(constraint(
                &id,
                ConstraintKind::AlignTop {
                    target: String::from("hub"),
                },
                &format!("{id} align_top hub"),
                i + 1,
            ));
        }

        let h_layout = solve_layout(&SolverInput {
            nodes: h_nodes,
            constraints: h_constraints,
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 20.0,
        })
        .expect("4 aligned east_of peers should solve");

        let h_hub = h_layout.rects["hub"];
        let mut prev_right = h_hub.x1;
        for i in 1..=4 {
            let r = h_layout.rects[&format!("peer{i}")];
            assert!(
                approx_eq(r.y0, h_hub.y0),
                "peer{i} must stay top-aligned with hub"
            );
            assert!(
                r.x0 >= prev_right + 20.0 - EPS,
                "peer{i} must stagger east of previous peer"
            );
            prev_right = r.x1;
        }
        let h_all: Vec<_> = h_layout.rects.values().copied().collect();
        for i in 0..h_all.len() {
            for j in (i + 1)..h_all.len() {
                assert!(!rects_overlap(h_all[i], h_all[j]));
            }
        }

        // Edge case: only p1 aligned to hub, plus p0 aligned to hub & p1 aligned to p0
        let mixed_a = solve_layout(&SolverInput {
            nodes: vec![
                node("hub", 100.0, 40.0, 1),
                node("p0", 120.0, 40.0, 2),
                node("p1", 100.0, 40.0, 3),
            ],
            constraints: vec![
                constraint(
                    "p0",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap: 20.0,
                        flush: false,
                    },
                    "p0 south_of hub",
                    2,
                ),
                constraint(
                    "p1",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap: 20.0,
                        flush: false,
                    },
                    "p1 south_of hub",
                    3,
                ),
                constraint(
                    "p1",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p1 align_x hub",
                    3,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 20.0,
        })
        .expect("mixed p0 unaligned + p1 aligned should solve");
        assert!(!rects_overlap(mixed_a.rects["p0"], mixed_a.rects["p1"]));
        assert!(!rects_overlap(mixed_a.rects["hub"], mixed_a.rects["p0"]));
        assert!(!rects_overlap(mixed_a.rects["hub"], mixed_a.rects["p1"]));

        let mixed_b = solve_layout(&SolverInput {
            nodes: vec![
                node("hub", 100.0, 40.0, 1),
                node("p0", 100.0, 40.0, 2),
                node("p1", 100.0, 40.0, 3),
            ],
            constraints: vec![
                constraint(
                    "p0",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap: 20.0,
                        flush: false,
                    },
                    "p0 south_of hub",
                    2,
                ),
                constraint(
                    "p0",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p0 align_x hub",
                    2,
                ),
                constraint(
                    "p1",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap: 20.0,
                        flush: false,
                    },
                    "p1 south_of hub",
                    3,
                ),
                constraint(
                    "p1",
                    ConstraintKind::AlignX {
                        target: String::from("p0"),
                    },
                    "p1 align_x p0",
                    3,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 20.0,
        })
        .expect("p0 aligned to hub + p1 aligned to p0 should solve");
        assert!(!rects_overlap(mixed_b.rects["p0"], mixed_b.rects["p1"]));
        assert!(!rects_overlap(mixed_b.rects["hub"], mixed_b.rects["p0"]));
        assert!(!rects_overlap(mixed_b.rects["hub"], mixed_b.rects["p1"]));
    }

    #[test]
    fn numeric_range_guards_reject_extreme_and_sub_minimum_values_critic_p2_6() {
        // Huge gap = 1e18
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![node("a", 80.0, 40.0, 1), node("b", 80.0, 40.0, 2)],
                constraints: vec![constraint(
                    "b",
                    ConstraintKind::EastOf {
                        target: String::from("a"),
                        gap: 1e18,
                        flush: false,
                    },
                    "huge gap",
                    2,
                )],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 16.0,
                default_gap: 24.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        // Huge fixed_w = 1e18
        let mut huge_fixed = node("a", 80.0, 40.0, 1);
        huge_fixed.fixed_w = Some(1e18);
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![huge_fixed],
                constraints: vec![],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 16.0,
                default_gap: 24.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));

        // Tiny fixed_w = 1e-5 (< MIN_FIXED_EXTENT)
        let mut tiny_fixed = node("a", 80.0, 40.0, 1);
        tiny_fixed.fixed_w = Some(1e-5);
        assert!(matches!(
            solve_layout(&SolverInput {
                nodes: vec![tiny_fixed],
                constraints: vec![],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 16.0,
                default_gap: 24.0,
            }),
            Err(SolverError::InvalidInput(_))
        ));
    }

    #[test]
    fn mus_group_descriptions_are_crisp_and_distinct_challenger_p2_3() {
        let mut z = container("z", 60.0, 60.0, 20.0, 16.0, 1);
        z.fixed_w = Some(100.0);

        let mut a = node("a", 60.0, 40.0, 2);
        a.fixed_w = Some(120.0);
        a.parent_id = Some(String::from("z"));

        let err = solve_layout(&SolverInput {
            nodes: vec![z, a],
            constraints: vec![],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 12.0,
            default_gap: 20.0,
        })
        .expect_err("oversized child inside fixed zone must be Overconstrained");

        match err {
            SolverError::Overconstrained { conflicts } => {
                let descs: Vec<&str> = conflicts.iter().map(|c| c.description.as_str()).collect();
                assert_eq!(
                    descs,
                    vec![
                        "fixed width of 'z' = 100",
                        "containment of 'a' inside 'z' (pad=16)",
                        "fixed width of 'a' = 120",
                    ]
                );
            }
            other => panic!("expected Overconstrained, got {other:?}"),
        }
    }

    #[test]
    fn quickxplain_exact_on_2052_alignment_chain_without_truncation_critic_p1() {
        // Group 0: irrelevant fixed width `n0=box(w=100)`.
        // Groups 1..=2050: chain of `align_left` links forcing `x[2050] == x[0]`.
        // Background: `east_of(n0)` requiring `x[2050] >= x[0] + min_w`.
        let n_links = 2_050_usize;
        let prefix: Vec<usize> = (0..=n_links).collect();
        let last = n_links + 1;
        let mut is_unsat = |selected: &[usize]| -> Result<bool, SolverError> {
            let mut present = vec![false; n_links + 2];
            for &idx in selected {
                present[idx] = true;
            }
            let has_all_links = (1..=n_links).all(|i| present[i]);
            Ok(has_all_links && present[last])
        };

        let active = super::quickxplain_with(&mut is_unsat, &[last], true, &prefix)
            .expect("exact quickxplain succeeds");
        assert_eq!(
            active.len(),
            n_links,
            "irrelevant group 0 must be dropped even past 4096 trials"
        );
        assert!(!active.contains(&0));
        assert_eq!(active, (1..=n_links).collect::<Vec<_>>());
    }

    #[test]
    fn flush_peer_declared_last_precedes_flexible_peer_without_overlap_critic_p2() {
        let make_constraints = |flush_first: bool| {
            let c_flex = SolverConstraint {
                node_id: String::from("b"),
                kind: ConstraintKind::EastOf {
                    target: String::from("a"),
                    gap: 48.0,
                    flush: false,
                },
                description: String::from("b east_of a"),
                provenance: prov(2),
            };
            let c_flex_align = SolverConstraint {
                node_id: String::from("b"),
                kind: ConstraintKind::AlignTop {
                    target: String::from("a"),
                },
                description: String::from("b align_top a"),
                provenance: prov(2),
            };
            let c_flush = SolverConstraint {
                node_id: String::from("c"),
                kind: ConstraintKind::EastOf {
                    target: String::from("a"),
                    gap: 0.0,
                    flush: true,
                },
                description: String::from("c east_of a flush"),
                provenance: prov(3),
            };
            let c_flush_align = SolverConstraint {
                node_id: String::from("c"),
                kind: ConstraintKind::AlignTop {
                    target: String::from("a"),
                },
                description: String::from("c align_top a"),
                provenance: prov(3),
            };
            if flush_first {
                vec![c_flush, c_flush_align, c_flex, c_flex_align]
            } else {
                vec![c_flex, c_flex_align, c_flush, c_flush_align]
            }
        };

        for flush_first in [false, true] {
            let a = node("a", 48.0, 32.0, 1);
            let b = node("b", 48.0, 32.0, 2);
            let mut c = node("c", 48.0, 32.0, 3);
            c.fixed_w = Some(120.0);
            let nodes = if flush_first {
                vec![a, c, b]
            } else {
                vec![a, b, c]
            };
            let solved = solve_layout(&SolverInput {
                nodes,
                constraints: make_constraints(flush_first),
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 24.0,
                default_gap: 48.0,
            })
            .expect("flush + flexible peers must solve cleanly");
            let ra = solved.rects["a"];
            let rb = solved.rects["b"];
            let rc = solved.rects["c"];
            assert!(
                (rc.x0 - ra.x1).abs() < 1e-3,
                "flush_first={flush_first}: c must remain flush to a: a={ra:?}, c={rc:?}"
            );
            assert!(
                rb.intersection_area(&rc) < 1e-6,
                "flush_first={flush_first}: b and c must not overlap: b={rb:?}, c={rc:?}"
            );
            assert!(
                rb.intersection_area(&ra) < 1e-6 && rc.intersection_area(&ra) < 1e-6,
                "flush_first={flush_first}: peers must not overlap anchor a"
            );
        }
    }

    #[test]
    fn tree_chain_peer_stagger_fu008_repro() {
        let gap = 24.0;
        let input = SolverInput {
            nodes: vec![
                node("hub", 120.0, 40.0, 1),
                node("p1", 100.0, 36.0, 2),
                node("p2", 100.0, 36.0, 3),
                node("q", 100.0, 36.0, 4),
            ],
            constraints: vec![
                constraint(
                    "p1",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap,
                        flush: false,
                    },
                    "p1 south_of hub",
                    2,
                ),
                constraint(
                    "p1",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p1 align_x hub",
                    2,
                ),
                constraint(
                    "p2",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap,
                        flush: false,
                    },
                    "p2 south_of hub",
                    3,
                ),
                constraint(
                    "p2",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p2 align_x hub",
                    3,
                ),
                constraint(
                    "q",
                    ConstraintKind::SouthOf {
                        target: String::from("p1"),
                        gap,
                        flush: false,
                    },
                    "q south_of p1",
                    4,
                ),
                constraint(
                    "q",
                    ConstraintKind::AlignX {
                        target: String::from("p1"),
                    },
                    "q align_x p1",
                    4,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: gap,
        };

        let layout = solve_layout(&input).expect("FU-008 tree-chain repro must solve");
        let rects: Vec<_> = layout.rects.values().copied().collect();
        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                assert!(
                    !rects_overlap(rects[i], rects[j]),
                    "unexpected overlap between {:?} and {:?}",
                    rects[i],
                    rects[j]
                );
            }
        }

        let r_p1 = layout.rects["p1"];
        let r_q = layout.rects["q"];
        let r_p2 = layout.rects["p2"];
        assert!(
            r_p2.y0 >= r_q.y1 + gap - 1e-3,
            "p2 must clear q by default_gap: p2={r_p2:?}, q={r_q:?}"
        );
        assert!(
            (r_q.y0 - (r_p1.y1 + gap)).abs() < 1e-3,
            "q must preserve preferred gap below p1: p1={r_p1:?}, q={r_q:?}"
        );
        assert!(
            (r_p2.y0 - (r_q.y1 + gap)).abs() < 1e-3,
            "p2 must hug default_gap below q: q={r_q:?}, p2={r_p2:?}"
        );
        assert_eq!(
            layout,
            solve_layout(&input).expect("repeated solve must be deterministic")
        );
    }

    #[test]
    fn tree_chain_peer_stagger_multilevel_and_branching() {
        let gap = 20.0;
        // Multi-level chains: hub -> p1 -> q1 -> q2, hub -> p2 -> r1, hub -> p3.
        let chain_layout = solve_layout(&SolverInput {
            nodes: vec![
                node("hub", 120.0, 40.0, 1),
                node("p1", 100.0, 36.0, 2),
                node("q1", 100.0, 36.0, 3),
                node("q2", 100.0, 36.0, 4),
                node("p2", 100.0, 36.0, 5),
                node("r1", 100.0, 36.0, 6),
                node("p3", 100.0, 36.0, 7),
            ],
            constraints: vec![
                constraint(
                    "p1",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap,
                        flush: false,
                    },
                    "p1 south_of hub",
                    2,
                ),
                constraint(
                    "p1",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p1 align_x hub",
                    2,
                ),
                constraint(
                    "q1",
                    ConstraintKind::SouthOf {
                        target: String::from("p1"),
                        gap,
                        flush: false,
                    },
                    "q1 south_of p1",
                    3,
                ),
                constraint(
                    "q1",
                    ConstraintKind::AlignX {
                        target: String::from("p1"),
                    },
                    "q1 align_x p1",
                    3,
                ),
                constraint(
                    "q2",
                    ConstraintKind::SouthOf {
                        target: String::from("q1"),
                        gap,
                        flush: false,
                    },
                    "q2 south_of q1",
                    4,
                ),
                constraint(
                    "q2",
                    ConstraintKind::AlignX {
                        target: String::from("q1"),
                    },
                    "q2 align_x q1",
                    4,
                ),
                constraint(
                    "p2",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap,
                        flush: false,
                    },
                    "p2 south_of hub",
                    5,
                ),
                constraint(
                    "p2",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p2 align_x hub",
                    5,
                ),
                constraint(
                    "r1",
                    ConstraintKind::SouthOf {
                        target: String::from("p2"),
                        gap,
                        flush: false,
                    },
                    "r1 south_of p2",
                    6,
                ),
                constraint(
                    "r1",
                    ConstraintKind::AlignX {
                        target: String::from("p2"),
                    },
                    "r1 align_x p2",
                    6,
                ),
                constraint(
                    "p3",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap,
                        flush: false,
                    },
                    "p3 south_of hub",
                    7,
                ),
                constraint(
                    "p3",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p3 align_x hub",
                    7,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: gap,
        })
        .expect("multi-level tree-chain layout must solve");

        let ordered = ["hub", "p1", "q1", "q2", "p2", "r1", "p3"];
        for pair in ordered.windows(2) {
            let prev = chain_layout.rects[pair[0]];
            let curr = chain_layout.rects[pair[1]];
            assert!(
                (curr.y0 - (prev.y1 + gap)).abs() < 1e-3,
                "{} must sit exactly {gap} below {}: prev={prev:?}, curr={curr:?}",
                pair[1],
                pair[0]
            );
        }
        let all_chain: Vec<_> = chain_layout.rects.values().copied().collect();
        for i in 0..all_chain.len() {
            for j in (i + 1)..all_chain.len() {
                assert!(!rects_overlap(all_chain[i], all_chain[j]));
            }
        }

        // Branching children under p1: q1 (height 36) and q2 (height 72) both south_of(p1).
        let branch_layout = solve_layout(&SolverInput {
            nodes: vec![
                node("hub", 120.0, 40.0, 1),
                node("p1", 100.0, 36.0, 2),
                node("q1", 90.0, 36.0, 3),
                node("q2", 90.0, 72.0, 4),
                node("p2", 100.0, 36.0, 5),
            ],
            constraints: vec![
                constraint(
                    "p1",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap,
                        flush: false,
                    },
                    "p1 south_of hub",
                    2,
                ),
                constraint(
                    "p1",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p1 align_x hub",
                    2,
                ),
                constraint(
                    "q1",
                    ConstraintKind::SouthOf {
                        target: String::from("p1"),
                        gap,
                        flush: false,
                    },
                    "q1 south_of p1",
                    3,
                ),
                constraint(
                    "q2",
                    ConstraintKind::SouthOf {
                        target: String::from("p1"),
                        gap,
                        flush: false,
                    },
                    "q2 south_of p1",
                    4,
                ),
                constraint(
                    "p2",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap,
                        flush: false,
                    },
                    "p2 south_of hub",
                    5,
                ),
                constraint(
                    "p2",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p2 align_x hub",
                    5,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: gap,
        })
        .expect("branching children layout must solve");

        let r_q1 = branch_layout.rects["q1"];
        let r_q2 = branch_layout.rects["q2"];
        let r_p2 = branch_layout.rects["p2"];
        assert!(r_p2.y0 >= r_q1.y1 + gap - 1e-3);
        assert!(r_p2.y0 >= r_q2.y1 + gap - 1e-3);
        let all_branch: Vec<_> = branch_layout.rects.values().copied().collect();
        for i in 0..all_branch.len() {
            for j in (i + 1)..all_branch.len() {
                assert!(!rects_overlap(all_branch[i], all_branch[j]));
            }
        }
    }

    #[test]
    fn tree_chain_peer_stagger_all_four_directions_symmetric() {
        let gap = 24.0;
        let dir_cases = [
            ("east", super::PeerSide::East),
            ("west", super::PeerSide::West),
            ("north", super::PeerSide::North),
            ("south", super::PeerSide::South),
        ];

        let mk_dir = |side: super::PeerSide, target: &str| match side {
            super::PeerSide::East => ConstraintKind::EastOf {
                target: target.to_owned(),
                gap,
                flush: false,
            },
            super::PeerSide::West => ConstraintKind::WestOf {
                target: target.to_owned(),
                gap,
                flush: false,
            },
            super::PeerSide::North => ConstraintKind::NorthOf {
                target: target.to_owned(),
                gap,
                flush: false,
            },
            super::PeerSide::South => ConstraintKind::SouthOf {
                target: target.to_owned(),
                gap,
                flush: false,
            },
        };
        let mk_align = |side: super::PeerSide, target: &str| {
            if side.is_horizontal() {
                ConstraintKind::AlignY {
                    target: target.to_owned(),
                }
            } else {
                ConstraintKind::AlignX {
                    target: target.to_owned(),
                }
            }
        };

        for (label, side) in dir_cases {
            let layout = solve_layout(&SolverInput {
                nodes: vec![
                    node("hub", 110.0, 44.0, 1),
                    node("p1", 96.0, 38.0, 2),
                    node("p2", 96.0, 38.0, 3),
                    node("q", 96.0, 38.0, 4),
                ],
                constraints: vec![
                    constraint("p1", mk_dir(side, "hub"), "p1 dir hub", 2),
                    constraint("p1", mk_align(side, "hub"), "p1 align hub", 2),
                    constraint("p2", mk_dir(side, "hub"), "p2 dir hub", 3),
                    constraint("p2", mk_align(side, "hub"), "p2 align hub", 3),
                    constraint("q", mk_dir(side, "p1"), "q dir p1", 4),
                    constraint("q", mk_align(side, "p1"), "q align p1", 4),
                ],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 16.0,
                default_gap: gap,
            })
            .expect("symmetric 4-direction chain must solve");

            let all: Vec<_> = layout.rects.values().copied().collect();
            for i in 0..all.len() {
                for j in (i + 1)..all.len() {
                    assert!(
                        !rects_overlap(all[i], all[j]),
                        "{label}: unexpected overlap {:?} vs {:?}",
                        all[i],
                        all[j]
                    );
                }
            }

            let r_hub = layout.rects["hub"];
            let r_p1 = layout.rects["p1"];
            let r_q = layout.rects["q"];
            let r_p2 = layout.rects["p2"];
            match side {
                super::PeerSide::East => {
                    assert!((r_p1.x0 - (r_hub.x1 + gap)).abs() < 1e-3, "{label}");
                    assert!((r_q.x0 - (r_p1.x1 + gap)).abs() < 1e-3, "{label}");
                    assert!((r_p2.x0 - (r_q.x1 + gap)).abs() < 1e-3, "{label}");
                }
                super::PeerSide::West => {
                    assert!((r_hub.x0 - (r_p1.x1 + gap)).abs() < 1e-3, "{label}");
                    assert!((r_p1.x0 - (r_q.x1 + gap)).abs() < 1e-3, "{label}");
                    assert!((r_q.x0 - (r_p2.x1 + gap)).abs() < 1e-3, "{label}");
                }
                super::PeerSide::North => {
                    assert!((r_hub.y0 - (r_p1.y1 + gap)).abs() < 1e-3, "{label}");
                    assert!((r_p1.y0 - (r_q.y1 + gap)).abs() < 1e-3, "{label}");
                    assert!((r_q.y0 - (r_p2.y1 + gap)).abs() < 1e-3, "{label}");
                }
                super::PeerSide::South => {
                    assert!((r_p1.y0 - (r_hub.y1 + gap)).abs() < 1e-3, "{label}");
                    assert!((r_q.y0 - (r_p1.y1 + gap)).abs() < 1e-3, "{label}");
                    assert!((r_p2.y0 - (r_q.y1 + gap)).abs() < 1e-3, "{label}");
                }
            }
        }
    }

    #[test]
    fn tree_chain_peer_stagger_diamond_no_conflict_or_overlap() {
        let gap = 24.0;
        let constraints = vec![
            constraint(
                "p1",
                ConstraintKind::SouthOf {
                    target: String::from("hub"),
                    gap,
                    flush: false,
                },
                "p1 south_of hub",
                2,
            ),
            constraint(
                "p1",
                ConstraintKind::AlignX {
                    target: String::from("hub"),
                },
                "p1 align_x hub",
                2,
            ),
            constraint(
                "p2",
                ConstraintKind::SouthOf {
                    target: String::from("hub"),
                    gap,
                    flush: false,
                },
                "p2 south_of hub",
                3,
            ),
            constraint(
                "p2",
                ConstraintKind::AlignX {
                    target: String::from("hub"),
                },
                "p2 align_x hub",
                3,
            ),
            constraint(
                "q",
                ConstraintKind::SouthOf {
                    target: String::from("p1"),
                    gap,
                    flush: false,
                },
                "q south_of p1",
                4,
            ),
            constraint(
                "q",
                ConstraintKind::AlignX {
                    target: String::from("p1"),
                },
                "q align_x p1",
                4,
            ),
            constraint(
                "q",
                ConstraintKind::SouthOf {
                    target: String::from("p2"),
                    gap,
                    flush: false,
                },
                "q south_of p2",
                5,
            ),
        ];

        // Test both forward and reversed declaration orders.
        for reverse in [false, true] {
            let mut nodes = vec![
                node("hub", 110.0, 40.0, 1),
                node("p1", 100.0, 36.0, 2),
                node("p2", 100.0, 36.0, 3),
                node("q", 100.0, 36.0, 4),
            ];
            if reverse {
                nodes.reverse();
            }
            let layout = solve_layout(&SolverInput {
                nodes,
                constraints: constraints.clone(),
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 16.0,
                default_gap: gap,
            })
            .expect("diamond layout must solve cleanly");

            let all: Vec<_> = layout.rects.values().copied().collect();
            for i in 0..all.len() {
                for j in (i + 1)..all.len() {
                    assert!(
                        !rects_overlap(all[i], all[j]),
                        "reverse={reverse}: diamond overlap {:?} vs {:?}",
                        all[i],
                        all[j]
                    );
                }
            }
            let r_hub = layout.rects["hub"];
            let r_p1 = layout.rects["p1"];
            let r_p2 = layout.rects["p2"];
            let r_q = layout.rects["q"];
            assert!(r_p1.y0 >= r_hub.y1 + gap - EPS);
            assert!(r_p2.y0 >= r_hub.y1 + gap - EPS);
            assert!(r_q.y0 >= r_p1.y1 + gap - EPS);
            assert!(r_q.y0 >= r_p2.y1 + gap - EPS);
        }
    }

    #[test]
    fn tree_chain_peer_stagger_explicit_peer_order_no_regression() {
        let gap = 24.0;
        let layout = solve_layout(&SolverInput {
            nodes: vec![
                node("hub", 110.0, 40.0, 1),
                node("p1", 100.0, 36.0, 2),
                node("p2", 100.0, 36.0, 3),
                node("q", 100.0, 36.0, 4),
            ],
            constraints: vec![
                constraint(
                    "p1",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap,
                        flush: false,
                    },
                    "p1 south_of hub",
                    2,
                ),
                constraint(
                    "p1",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p1 align_x hub",
                    2,
                ),
                constraint(
                    "p2",
                    ConstraintKind::SouthOf {
                        target: String::from("hub"),
                        gap,
                        flush: false,
                    },
                    "p2 south_of hub",
                    3,
                ),
                constraint(
                    "p2",
                    ConstraintKind::AlignX {
                        target: String::from("hub"),
                    },
                    "p2 align_x hub",
                    3,
                ),
                constraint(
                    "p2",
                    ConstraintKind::SouthOf {
                        target: String::from("p1"),
                        gap,
                        flush: false,
                    },
                    "p2 south_of p1",
                    3,
                ),
                constraint(
                    "q",
                    ConstraintKind::SouthOf {
                        target: String::from("p1"),
                        gap,
                        flush: false,
                    },
                    "q south_of p1",
                    4,
                ),
                constraint(
                    "q",
                    ConstraintKind::AlignX {
                        target: String::from("p1"),
                    },
                    "q align_x p1",
                    4,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: gap,
        })
        .expect("explicit p2 south_of p1 with sibling child q must solve");

        let all: Vec<_> = layout.rects.values().copied().collect();
        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert!(
                    !rects_overlap(all[i], all[j]),
                    "unexpected overlap {:?} vs {:?}",
                    all[i],
                    all[j]
                );
            }
        }
        assert!(layout.rects["p2"].y0 >= layout.rects["p1"].y1 + gap - EPS);
        assert!(layout.rects["q"].y0 >= layout.rects["p1"].y1 + gap - EPS);
    }

    #[test]
    fn soft_layout_seed_lr_tb_override_and_validation() {
        use std::collections::BTreeMap;

        use super::{SoftLayoutSeed, SoftSeedDir, solve_layout_with_seed};

        let layers = BTreeMap::from([
            (String::from("a"), (0, 0)),
            (String::from("b"), (1, 0)),
            (String::from("c"), (1, 1)),
            (String::from("d"), (2, 0)),
        ]);

        let base_input = SolverInput {
            nodes: vec![
                node("a", 80.0, 40.0, 1),
                node("b", 100.0, 40.0, 2),
                node("c", 90.0, 40.0, 3),
                node("d", 80.0, 40.0, 4),
            ],
            constraints: Vec::new(),
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 32.0,
        };

        // 1. LR seeding: rank progression along X, within-rank along Y, leading edges aligned.
        let lr_seed = SoftLayoutSeed {
            dir: SoftSeedDir::Lr,
            rank_gap: 60.0,
            node_gap: 28.0,
            scopes: vec![(None, layers.clone())],
        };
        let lr = solve_layout_with_seed(&base_input, Some(&lr_seed)).expect("LR seed solves");
        assert!((lr.rects["b"].x0 - (lr.rects["a"].x1 + 60.0)).abs() < 1e-3);
        assert!((lr.rects["c"].x0 - lr.rects["b"].x0).abs() < 1e-3);
        assert!((lr.rects["c"].y0 - (lr.rects["b"].y1 + 28.0)).abs() < 1e-3);
        let rank1_max_x = lr.rects["b"].x1.max(lr.rects["c"].x1);
        assert!((lr.rects["d"].x0 - (rank1_max_x + 60.0)).abs() < 1e-3);

        // 2. TB seeding: rank progression along Y, within-rank along X.
        let tb_seed = SoftLayoutSeed {
            dir: SoftSeedDir::Tb,
            rank_gap: 50.0,
            node_gap: 24.0,
            scopes: vec![(None, layers.clone())],
        };
        let tb = solve_layout_with_seed(&base_input, Some(&tb_seed)).expect("TB seed solves");
        assert!((tb.rects["b"].y0 - (tb.rects["a"].y1 + 50.0)).abs() < 1e-3);
        assert!((tb.rects["c"].y0 - tb.rects["b"].y0).abs() < 1e-3);
        assert!((tb.rects["c"].x0 - (tb.rects["b"].x1 + 24.0)).abs() < 1e-3);
        let rank1_max_y = tb.rects["b"].y1.max(tb.rects["c"].y1);
        assert!((tb.rects["d"].y0 - (rank1_max_y + 50.0)).abs() < 1e-3);

        // 3. Explicit hard override opposite to seeded rank never triggers OVERCONSTRAINED.
        let override_input = SolverInput {
            constraints: vec![constraint(
                "b",
                ConstraintKind::WestOf {
                    target: String::from("a"),
                    gap: 40.0,
                    flush: false,
                },
                "b west_of a",
                2,
            )],
            ..base_input.clone()
        };
        let overridden = solve_layout_with_seed(&override_input, Some(&lr_seed))
            .expect("explicit override must solve without OVERCONSTRAINED");
        assert!(overridden.rects["b"].x1 <= overridden.rects["a"].x0 - 40.0 + EPS);
        assert!(overridden.rects["c"].x0 >= overridden.rects["a"].x1 + 60.0 - EPS);

        // 4. Negative seed gap rejected cleanly as InvalidInput.
        let bad_seed = SoftLayoutSeed {
            dir: SoftSeedDir::Lr,
            rank_gap: -1.0,
            node_gap: 20.0,
            scopes: vec![(None, layers)],
        };
        assert!(matches!(
            solve_layout_with_seed(&base_input, Some(&bad_seed)),
            Err(SolverError::InvalidInput(_))
        ));
    }

    #[test]
    fn soft_layout_seed_handles_hard_alignment_overrides_without_collisions() {
        use std::collections::BTreeMap;

        use super::{SoftLayoutSeed, SoftSeedDir, SolvedLayout, solve_layout_with_seed};

        let assert_no_sibling_overlaps =
            |label: &str, input: &SolverInput, layout: &SolvedLayout| {
                for i in 0..input.nodes.len() {
                    for j in (i + 1)..input.nodes.len() {
                        let ni = &input.nodes[i];
                        let nj = &input.nodes[j];
                        if ni.parent_id == nj.parent_id && !ni.is_container && !nj.is_container {
                            let ri = layout.rects[&ni.id];
                            let rj = layout.rects[&nj.id];
                            assert!(
                                !rects_overlap(ri, rj),
                                "{label}: `{}` {:?} overlaps `{}` {:?}",
                                ni.id,
                                ri,
                                nj.id,
                                rj
                            );
                        }
                    }
                }
            };

        let make_seed = |dir: SoftSeedDir, pairs: &[(&str, usize, usize)]| SoftLayoutSeed {
            dir,
            rank_gap: 72.0,
            node_gap: 28.0,
            scopes: vec![(
                None,
                pairs
                    .iter()
                    .map(|&(id, r, o)| (String::from(id), (r, o)))
                    .collect::<BTreeMap<_, _>>(),
            )],
        };

        // 1. Cross-rank primary alignments in LR & TB (align_x/left/right in LR, align_y/top/bottom in TB).
        let primary_cases: Vec<(&str, SoftSeedDir, ConstraintKind)> = vec![
            (
                "lr_align_x",
                SoftSeedDir::Lr,
                ConstraintKind::AlignX {
                    target: String::from("a"),
                },
            ),
            (
                "lr_align_left",
                SoftSeedDir::Lr,
                ConstraintKind::AlignLeft {
                    target: String::from("a"),
                },
            ),
            (
                "lr_align_right",
                SoftSeedDir::Lr,
                ConstraintKind::AlignRight {
                    target: String::from("a"),
                },
            ),
            (
                "tb_align_y",
                SoftSeedDir::Tb,
                ConstraintKind::AlignY {
                    target: String::from("a"),
                },
            ),
            (
                "tb_align_top",
                SoftSeedDir::Tb,
                ConstraintKind::AlignTop {
                    target: String::from("a"),
                },
            ),
            (
                "tb_align_bottom",
                SoftSeedDir::Tb,
                ConstraintKind::AlignBottom {
                    target: String::from("a"),
                },
            ),
        ];
        for (label, dir, kind) in primary_cases {
            let input = SolverInput {
                nodes: vec![node("a", 80.0, 40.0, 1), node("b", 100.0, 40.0, 2)],
                constraints: vec![constraint("b", kind, label, 2)],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 16.0,
                default_gap: 28.0,
            };
            let seed = make_seed(dir, &[("a", 0, 0), ("b", 1, 0)]);
            let layout = solve_layout_with_seed(&input, Some(&seed))
                .unwrap_or_else(|e| panic!("{label} failed: {e}"));
            assert_no_sibling_overlaps(label, &input, &layout);
        }

        // 2. Within-rank perpendicular alignments (no edge between pair, or siblings sharing rank).
        for (label, dir, kind) in [
            (
                "lr_within_rank_align_y",
                SoftSeedDir::Lr,
                ConstraintKind::AlignY {
                    target: String::from("a"),
                },
            ),
            (
                "tb_within_rank_align_x",
                SoftSeedDir::Tb,
                ConstraintKind::AlignX {
                    target: String::from("a"),
                },
            ),
        ] {
            let input = SolverInput {
                nodes: vec![node("a", 80.0, 40.0, 1), node("b", 90.0, 40.0, 2)],
                constraints: vec![constraint("b", kind, label, 2)],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 16.0,
                default_gap: 28.0,
            };
            let seed = make_seed(dir, &[("a", 0, 0), ("b", 0, 1)]);
            let layout = solve_layout_with_seed(&input, Some(&seed))
                .unwrap_or_else(|e| panic!("{label} failed: {e}"));
            assert_no_sibling_overlaps(label, &input, &layout);
        }

        // 3. 3-node chain `a -> b -> c` with `c | align_x(a)` in LR: a & c stack vertically, b clears both.
        let chain_input = SolverInput {
            nodes: vec![
                node("a", 80.0, 40.0, 1),
                node("b", 80.0, 40.0, 2),
                node("c", 100.0, 40.0, 3),
            ],
            constraints: vec![constraint(
                "c",
                ConstraintKind::AlignX {
                    target: String::from("a"),
                },
                "c align_x a",
                3,
            )],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 28.0,
        };
        let chain_seed = make_seed(SoftSeedDir::Lr, &[("a", 0, 0), ("b", 1, 0), ("c", 2, 0)]);
        let chain_layout =
            solve_layout_with_seed(&chain_input, Some(&chain_seed)).expect("3-node chain solves");
        assert_no_sibling_overlaps("chain_align_x", &chain_input, &chain_layout);
        let ac_cx_diff = ((chain_layout.rects["a"].x0 + chain_layout.rects["a"].x1)
            - (chain_layout.rects["c"].x0 + chain_layout.rects["c"].x1))
            .abs();
        assert!(
            ac_cx_diff < 1e-3,
            "a and c centers must align on X: {ac_cx_diff}"
        );
        let rank0_max_x = chain_layout.rects["a"].x1.max(chain_layout.rects["c"].x1);
        assert!(chain_layout.rects["b"].x0 >= rank0_max_x + 72.0 - EPS);

        // 4. Inside a container and cross-container alignment.
        let mut z = node("z", 40.0, 40.0, 1);
        z.is_container = true;
        z.header_reserve = 28.0;
        z.pad = 16.0;
        let mut n1 = node("n1", 80.0, 40.0, 2);
        n1.parent_id = Some(String::from("z"));
        let mut n2 = node("n2", 80.0, 40.0, 3);
        n2.parent_id = Some(String::from("z"));
        let ext = node("ext", 80.0, 40.0, 4);
        let zone_input = SolverInput {
            nodes: vec![z, n1, n2, ext],
            constraints: vec![
                constraint(
                    "n2",
                    ConstraintKind::AlignX {
                        target: String::from("n1"),
                    },
                    "n2 align_x n1",
                    3,
                ),
                constraint(
                    "ext",
                    ConstraintKind::AlignX {
                        target: String::from("n1"),
                    },
                    "ext align_x n1",
                    4,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 28.0,
        };
        let zone_seed = SoftLayoutSeed {
            dir: SoftSeedDir::Lr,
            rank_gap: 72.0,
            node_gap: 28.0,
            scopes: vec![
                (
                    None,
                    BTreeMap::from([(String::from("z"), (0, 0)), (String::from("ext"), (1, 0))]),
                ),
                (
                    Some(String::from("z")),
                    BTreeMap::from([(String::from("n1"), (0, 0)), (String::from("n2"), (1, 0))]),
                ),
            ],
        };
        let zone_layout =
            solve_layout_with_seed(&zone_input, Some(&zone_seed)).expect("zoned align solves");
        assert_no_sibling_overlaps("zoned_cross_align", &zone_input, &zone_layout);
        assert!(!rects_overlap(
            zone_layout.rects["z"],
            zone_layout.rects["ext"]
        ));
    }

    #[test]
    fn soft_layout_seed_single_alignment_fuzz_400_cases() {
        use std::collections::BTreeMap;

        use super::{SoftLayoutSeed, SoftSeedDir, solve_layout_with_seed};

        let mut rng: u64 = 20_261_220;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for case_idx in 0..400 {
            let n_total = 3 + (next_u64() as usize % 10); // 3..=12
            let n_zones = (next_u64() as usize % 3).min(n_total / 3); // 0..=2
            let dir = if next_u64().is_multiple_of(2) {
                SoftSeedDir::Lr
            } else {
                SoftSeedDir::Tb
            };

            let mut nodes = Vec::with_capacity(n_total);
            let mut scope_members: BTreeMap<Option<String>, Vec<String>> = BTreeMap::new();
            for z in 0..n_zones {
                let id = format!("z{z}");
                let mut spec = node(&id, 40.0, 40.0, (z + 1) as u32);
                spec.is_container = true;
                spec.header_reserve = 28.0;
                spec.pad = 14.0;
                nodes.push(spec);
                scope_members.entry(None).or_default().push(id);
            }
            for i in n_zones..n_total {
                let id = format!("n{i}");
                let w = 60.0 + (next_u64() % 70) as f64;
                let h = 32.0 + (next_u64() % 30) as f64;
                let mut spec = node(&id, w, h, (i + 1) as u32);
                let parent = if n_zones > 0 && next_u64().is_multiple_of(2) {
                    Some(format!("z{}", next_u64() as usize % n_zones))
                } else {
                    None
                };
                spec.parent_id = parent.clone();
                scope_members.entry(parent).or_default().push(id);
                nodes.push(spec);
            }

            let mut scopes = Vec::new();
            for (parent, members) in &scope_members {
                let max_ranks = (members.len()).clamp(1, 4);
                let mut layer_map = BTreeMap::new();
                let mut rank_orders = vec![0usize; max_ranks];
                for m in members {
                    let r = next_u64() as usize % max_ranks;
                    let o = rank_orders[r];
                    rank_orders[r] += 1;
                    layer_map.insert(m.clone(), (r, o));
                }
                scopes.push((parent.clone(), layer_map));
            }

            // Pick a single random alignment between two non-ancestor solid nodes.
            let solid_ids: Vec<(String, Option<String>)> = nodes
                .iter()
                .filter(|n| !n.is_container)
                .map(|n| (n.id.clone(), n.parent_id.clone()))
                .collect();
            let a_idx = next_u64() as usize % solid_ids.len();
            let mut b_idx = next_u64() as usize % solid_ids.len();
            if b_idx == a_idx {
                b_idx = (a_idx + 1) % solid_ids.len();
            }
            let target = solid_ids[a_idx].0.clone();
            let subj = solid_ids[b_idx].0.clone();
            let kind = match next_u64() % 6 {
                0 => ConstraintKind::AlignX { target },
                1 => ConstraintKind::AlignY { target },
                2 => ConstraintKind::AlignLeft { target },
                3 => ConstraintKind::AlignRight { target },
                4 => ConstraintKind::AlignTop { target },
                _ => ConstraintKind::AlignBottom { target },
            };

            let input = SolverInput {
                nodes,
                constraints: vec![constraint(&subj, kind.clone(), "fuzz align", 99)],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 16.0,
                default_gap: 28.0,
            };
            let seed = SoftLayoutSeed {
                dir,
                rank_gap: 72.0,
                node_gap: 28.0,
                scopes,
            };
            let layout = solve_layout_with_seed(&input, Some(&seed))
                .unwrap_or_else(|e| panic!("fuzz case {case_idx} failed: {e}"));

            for i in 0..input.nodes.len() {
                for j in (i + 1)..input.nodes.len() {
                    let ni = &input.nodes[i];
                    let nj = &input.nodes[j];
                    if ni.parent_id == nj.parent_id {
                        let ri = layout.rects[&ni.id];
                        let rj = layout.rects[&nj.id];
                        assert!(
                            !rects_overlap(ri, rj),
                            "fuzz case {case_idx} ({dir:?}, {subj} {kind:?}): `{}` {:?} overlaps `{}` {:?}",
                            ni.id,
                            ri,
                            nj.id,
                            rj
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn soft_layout_seed_reconciles_mixed_cross_rank_and_directional_overrides() {
        use std::collections::BTreeMap;

        use super::{SoftLayoutSeed, SoftSeedDir, SolvedLayout, solve_layout_with_seed};

        let make_seed = |dir: SoftSeedDir, pairs: &[(&str, usize, usize)]| SoftLayoutSeed {
            dir,
            rank_gap: 72.0,
            node_gap: 28.0,
            scopes: vec![(
                None,
                pairs
                    .iter()
                    .map(|&(id, r, o)| (String::from(id), (r, o)))
                    .collect::<BTreeMap<_, _>>(),
            )],
        };

        let assert_clean = |label: &str, input: &SolverInput, layout: &SolvedLayout| {
            for i in 0..input.nodes.len() {
                for j in (i + 1)..input.nodes.len() {
                    let ni = &input.nodes[i];
                    let nj = &input.nodes[j];
                    if ni.parent_id == nj.parent_id {
                        let ri = layout.rects[&ni.id];
                        let rj = layout.rects[&nj.id];
                        assert!(
                            !rects_overlap(ri, rj),
                            "{label}: `{}` {:?} overlaps `{}` {:?}",
                            ni.id,
                            ri,
                            nj.id,
                            rj
                        );
                    }
                }
            }
        };

        // Critic A (LR & TB): `b | north_of(a)`, `c | align_x(b)`, `a -> b`.
        let critic_a_lr = SolverInput {
            nodes: vec![
                node("a", 48.0, 39.6, 1),
                node("b", 48.0, 39.6, 2),
                node("c", 48.0, 39.6, 3),
            ],
            constraints: vec![
                constraint(
                    "b",
                    ConstraintKind::NorthOf {
                        target: String::from("a"),
                        gap: 30.0,
                        flush: false,
                    },
                    "b north_of a",
                    2,
                ),
                constraint(
                    "c",
                    ConstraintKind::AlignX {
                        target: String::from("b"),
                    },
                    "c align_x b",
                    3,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 28.0,
        };
        let lr_a = solve_layout_with_seed(
            &critic_a_lr,
            Some(&make_seed(
                SoftSeedDir::Lr,
                &[("a", 0, 0), ("b", 1, 0), ("c", 0, 1)],
            )),
        )
        .expect("critic A LR solves");
        assert_clean("critic_a_lr", &critic_a_lr, &lr_a);

        // Critic B: opposing cross-rank `align_y` overrides (`c | align_y(b)`, `d | align_y(a)`).
        let critic_b = SolverInput {
            nodes: vec![
                node("a", 48.0, 39.6, 1),
                node("b", 48.0, 39.6, 2),
                node("c", 48.0, 39.6, 3),
                node("d", 48.0, 39.6, 4),
            ],
            constraints: vec![
                constraint(
                    "c",
                    ConstraintKind::AlignY {
                        target: String::from("b"),
                    },
                    "c align_y b",
                    3,
                ),
                constraint(
                    "d",
                    ConstraintKind::AlignY {
                        target: String::from("a"),
                    },
                    "d align_y a",
                    4,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 28.0,
        };
        let out_b = solve_layout_with_seed(
            &critic_b,
            Some(&make_seed(
                SoftSeedDir::Lr,
                &[("a", 0, 0), ("b", 0, 1), ("c", 1, 0), ("d", 1, 1)],
            )),
        )
        .expect("critic B solves");
        assert_clean("critic_b", &critic_b, &out_b);

        // Critic C: `a -> b -> c` with `c | east_of(a, gap=20)` keeps exact 20 px gap and separates `b`.
        let critic_c = SolverInput {
            nodes: vec![
                node("a", 48.0, 39.6, 1),
                node("b", 48.0, 39.6, 2),
                node("c", 48.0, 39.6, 3),
            ],
            constraints: vec![constraint(
                "c",
                ConstraintKind::EastOf {
                    target: String::from("a"),
                    gap: 20.0,
                    flush: false,
                },
                "c east_of a",
                3,
            )],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 28.0,
        };
        let out_c = solve_layout_with_seed(
            &critic_c,
            Some(&make_seed(
                SoftSeedDir::Lr,
                &[("a", 0, 0), ("b", 1, 0), ("c", 2, 0)],
            )),
        )
        .expect("critic C solves");
        assert_clean("critic_c", &critic_c, &out_c);
        assert!(
            ((out_c.rects["c"].x0 - out_c.rects["a"].x1) - 20.0).abs() < 1e-2,
            "critic C must preserve exact east_of gap=20: a={:?} c={:?}",
            out_c.rects["a"],
            out_c.rects["c"]
        );

        // Critic C-var1 / Challenger omitted-rank: `c -> a -> b`, `b | west_of(a)`.
        let critic_c_var1 = SolverInput {
            nodes: vec![
                node("a", 48.0, 39.6, 1),
                node("b", 48.0, 39.6, 2),
                node("c", 48.0, 39.6, 3),
            ],
            constraints: vec![constraint(
                "b",
                ConstraintKind::WestOf {
                    target: String::from("a"),
                    gap: 30.0,
                    flush: false,
                },
                "b west_of a",
                2,
            )],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 28.0,
        };
        let out_c1 = solve_layout_with_seed(
            &critic_c_var1,
            Some(&make_seed(
                SoftSeedDir::Lr,
                &[("c", 0, 0), ("a", 1, 0), ("b", 2, 0)],
            )),
        )
        .expect("critic C-var1 solves");
        assert_clean("critic_c_var1", &critic_c_var1, &out_c1);

        // Challenger P2-B: 3-node 0-edge `c | north_of(a, gap=30)` (LR) and `west_of`/`east_of` (TB).
        for (label, dir, kind) in [
            (
                "p2b_lr_north_of",
                SoftSeedDir::Lr,
                ConstraintKind::NorthOf {
                    target: String::from("a"),
                    gap: 30.0,
                    flush: false,
                },
            ),
            (
                "p2b_tb_west_of",
                SoftSeedDir::Tb,
                ConstraintKind::WestOf {
                    target: String::from("a"),
                    gap: 30.0,
                    flush: false,
                },
            ),
            (
                "p2b_tb_east_of",
                SoftSeedDir::Tb,
                ConstraintKind::EastOf {
                    target: String::from("a"),
                    gap: 30.0,
                    flush: false,
                },
            ),
        ] {
            let inp = SolverInput {
                nodes: vec![
                    node("a", 48.0, 39.6, 1),
                    node("b", 48.0, 39.6, 2),
                    node("c", 48.0, 39.6, 3),
                ],
                constraints: vec![constraint("c", kind, label, 3)],
                canvas_w: None,
                canvas_h: None,
                canvas_pad: 16.0,
                default_gap: 28.0,
            };
            let out = solve_layout_with_seed(
                &inp,
                Some(&make_seed(dir, &[("a", 0, 0), ("b", 0, 1), ("c", 0, 2)])),
            )
            .unwrap_or_else(|e| panic!("{label} failed: {e}"));
            assert_clean(label, &inp, &out);
        }

        // Challenger P2-A': 5-node TB cross-rank `align_left` / `align_x`.
        let p2a_prime = SolverInput {
            nodes: vec![
                node("a", 98.0, 40.0, 1),
                node("b", 56.0, 40.0, 2),
                node("c", 96.0, 40.0, 3),
                node("d", 89.0, 40.0, 4),
                node("e", 98.0, 40.0, 5),
            ],
            constraints: vec![
                constraint(
                    "c",
                    ConstraintKind::AlignLeft {
                        target: String::from("b"),
                    },
                    "c align_left b",
                    3,
                ),
                constraint(
                    "e",
                    ConstraintKind::AlignX {
                        target: String::from("a"),
                    },
                    "e align_x a",
                    5,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 28.0,
        };
        let out_p2ap = solve_layout_with_seed(
            &p2a_prime,
            Some(&make_seed(
                SoftSeedDir::Tb,
                &[
                    ("a", 0, 0),
                    ("b", 0, 1),
                    ("d", 0, 2),
                    ("c", 1, 0),
                    ("e", 1, 1),
                ],
            )),
        )
        .expect("p2a_prime solves");
        assert_clean("p2a_prime", &p2a_prime, &out_p2ap);
    }

    #[test]
    fn soft_layout_seed_differential_fuzz_never_worse_than_manual() {
        use std::collections::BTreeMap;

        use super::{SoftLayoutSeed, SoftSeedDir, find_sibling_overlaps, solve_layout_with_seed};

        let mut rng: u64 = 0x5C01_7A22_2026_1221;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let random_align = |target: String, pick: u64| match pick % 6 {
            0 => ConstraintKind::AlignX { target },
            1 => ConstraintKind::AlignY { target },
            2 => ConstraintKind::AlignLeft { target },
            3 => ConstraintKind::AlignRight { target },
            4 => ConstraintKind::AlignTop { target },
            _ => ConstraintKind::AlignBottom { target },
        };
        let random_dir = |target: String, gap: f64, pick: u64| match pick % 4 {
            0 => ConstraintKind::EastOf {
                target,
                gap,
                flush: false,
            },
            1 => ConstraintKind::WestOf {
                target,
                gap,
                flush: false,
            },
            2 => ConstraintKind::SouthOf {
                target,
                gap,
                flush: false,
            },
            _ => ConstraintKind::NorthOf {
                target,
                gap,
                flush: false,
            },
        };

        let mut manual_clean_checked = 0usize;
        // 4 categories x 160 cases = 640 cases across LR & TB.
        for category in 0..4 {
            for case_idx in 0..160 {
                let n_total = 4 + (next_u64() as usize % 7); // 4..=10
                let n_zones = if category == 3 { 1 } else { 0 };
                let dir = if (case_idx % 2) == 0 {
                    SoftSeedDir::Lr
                } else {
                    SoftSeedDir::Tb
                };

                let mut nodes = Vec::with_capacity(n_total);
                let mut scope_members: BTreeMap<Option<String>, Vec<String>> = BTreeMap::new();
                if n_zones == 1 {
                    let mut z = node("z0", 40.0, 40.0, 1);
                    z.is_container = true;
                    z.header_reserve = 28.0;
                    z.pad = 14.0;
                    nodes.push(z);
                    scope_members
                        .entry(None)
                        .or_default()
                        .push(String::from("z0"));
                }
                for i in n_zones..n_total {
                    let id = format!("n{i}");
                    let w = 48.0 + (next_u64() % 56) as f64;
                    let h = 36.0 + (next_u64() % 24) as f64;
                    let mut spec = node(&id, w, h, (i + 1) as u32);
                    let parent = if n_zones == 1 && next_u64().is_multiple_of(2) {
                        Some(String::from("z0"))
                    } else {
                        None
                    };
                    spec.parent_id = parent.clone();
                    scope_members.entry(parent).or_default().push(id);
                    nodes.push(spec);
                }

                let mut scopes = Vec::new();
                for (parent, members) in &scope_members {
                    let max_ranks = members.len().clamp(1, 4);
                    let mut layer_map = BTreeMap::new();
                    let mut rank_orders = vec![0usize; max_ranks];
                    for m in members {
                        let r = next_u64() as usize % max_ranks;
                        let o = rank_orders[r];
                        rank_orders[r] += 1;
                        layer_map.insert(m.clone(), (r, o));
                    }
                    scopes.push((parent.clone(), layer_map));
                }

                let solid_ids: Vec<String> = nodes
                    .iter()
                    .filter(|n| !n.is_container)
                    .map(|n| n.id.clone())
                    .collect();
                let mut constraints = Vec::new();
                let n_align = match category {
                    0 | 3 => 1 + (next_u64() as usize % 3),
                    1 => 0,
                    _ => 1 + (next_u64() as usize % 2),
                };
                let n_dir = match category {
                    1 | 2 => 1 + (next_u64() as usize % 2),
                    _ => 0,
                };
                for k in 0..n_align {
                    let a = next_u64() as usize % solid_ids.len();
                    let mut b = next_u64() as usize % solid_ids.len();
                    if b == a {
                        b = (a + 1) % solid_ids.len();
                    }
                    constraints.push(constraint(
                        &solid_ids[b],
                        random_align(solid_ids[a].clone(), next_u64()),
                        "fuzz align",
                        (20 + k) as u32,
                    ));
                }
                for k in 0..n_dir {
                    let a = next_u64() as usize % solid_ids.len();
                    let mut b = next_u64() as usize % solid_ids.len();
                    if b == a {
                        b = (a + 1) % solid_ids.len();
                    }
                    let gap = 16.0 + (next_u64() % 30) as f64;
                    constraints.push(constraint(
                        &solid_ids[b],
                        random_dir(solid_ids[a].clone(), gap, next_u64()),
                        "fuzz dir",
                        (40 + k) as u32,
                    ));
                }

                let id_to_idx: BTreeMap<String, usize> = nodes
                    .iter()
                    .enumerate()
                    .map(|(i, n)| (n.id.clone(), i))
                    .collect();
                let eff_parent: Vec<Option<usize>> = nodes
                    .iter()
                    .map(|n| n.parent_id.as_ref().map(|p| id_to_idx[p]))
                    .collect();
                let input = SolverInput {
                    nodes,
                    constraints,
                    canvas_w: None,
                    canvas_h: None,
                    canvas_pad: 16.0,
                    default_gap: 28.0,
                };
                let seed = SoftLayoutSeed {
                    dir,
                    rank_gap: 72.0,
                    node_gap: 28.0,
                    scopes,
                };

                let Ok(manual) = solve_layout_with_seed(&input, None) else {
                    continue;
                };
                let manual_raw: Vec<[f64; 4]> = input
                    .nodes
                    .iter()
                    .map(|n| {
                        let r = manual.rects[&n.id];
                        [r.x0, r.y0, r.x1, r.y1]
                    })
                    .collect();
                if !find_sibling_overlaps(&manual_raw, &eff_parent).is_empty() {
                    continue;
                }
                manual_clean_checked += 1;

                let layered = solve_layout_with_seed(&input, Some(&seed)).unwrap_or_else(|e| {
                    panic!("cat={category} case={case_idx} manual ok but layered err: {e}")
                });
                let layered_raw: Vec<[f64; 4]> = input
                    .nodes
                    .iter()
                    .map(|n| {
                        let r = layered.rects[&n.id];
                        [r.x0, r.y0, r.x1, r.y1]
                    })
                    .collect();
                let layered_ov = find_sibling_overlaps(&layered_raw, &eff_parent);
                assert!(
                    layered_ov.is_empty(),
                    "cat={category} case={case_idx} ({dir:?}) manual clean but layered overlaps {layered_ov:?}: {:?}",
                    input.constraints
                );

                // Determinism check (P2-C / P3-L): second solve must be bit-identical.
                let layered2 = solve_layout_with_seed(&input, Some(&seed)).unwrap_or_else(|e| {
                    panic!("cat={category} case={case_idx} second layered solve err: {e}")
                });
                for n in &input.nodes {
                    let r1 = layered.rects[&n.id];
                    let r2 = layered2.rects[&n.id];
                    assert_eq!(
                        (
                            r1.x0.to_bits(),
                            r1.y0.to_bits(),
                            r1.x1.to_bits(),
                            r1.y1.to_bits()
                        ),
                        (
                            r2.x0.to_bits(),
                            r2.y0.to_bits(),
                            r2.x1.to_bits(),
                            r2.y1.to_bits()
                        ),
                        "cat={category} case={case_idx} ({dir:?}) nondeterministic node `{}`: {r1:?} vs {r2:?}",
                        n.id
                    );
                }
            }
        }
        assert!(
            manual_clean_checked >= 350,
            "expected >= 350 manual-clean differential cases, got {manual_clean_checked}"
        );
    }

    #[test]
    fn soft_layout_seed_challenger_9node_repro_is_deterministic_across_40_runs() {
        use std::collections::BTreeMap;

        use super::{SoftLayoutSeed, SoftSeedDir, find_sibling_overlaps, solve_layout_with_seed};

        let dims = [
            ("n0", 61.0, 41.0),
            ("n1", 54.0, 51.0),
            ("n2", 74.0, 48.0),
            ("n3", 90.0, 42.0),
            ("n4", 63.0, 50.0),
            ("n5", 55.0, 44.0),
            ("n6", 100.0, 48.0),
            ("n7", 98.0, 51.0),
            ("n8", 48.0, 56.0),
        ];
        let nodes: Vec<SolverNodeSpec> = dims
            .iter()
            .enumerate()
            .map(|(i, &(id, w, h))| node(id, w, h, (i + 1) as u32))
            .collect();
        let input = SolverInput {
            nodes,
            constraints: vec![constraint(
                "n2",
                ConstraintKind::EastOf {
                    target: String::from("n1"),
                    gap: 28.0,
                    flush: false,
                },
                "n2 east_of n1",
                3,
            )],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 28.0,
        };
        let seed = SoftLayoutSeed {
            dir: SoftSeedDir::Lr,
            rank_gap: 72.0,
            node_gap: 28.0,
            scopes: vec![(
                None,
                BTreeMap::from([
                    (String::from("n0"), (0, 0)),
                    (String::from("n1"), (0, 1)),
                    (String::from("n2"), (0, 2)),
                    (String::from("n4"), (0, 3)),
                    (String::from("n5"), (0, 4)),
                    (String::from("n3"), (1, 0)),
                    (String::from("n6"), (2, 0)),
                    (String::from("n7"), (3, 0)),
                    (String::from("n8"), (4, 0)),
                ]),
            )],
        };
        let eff_parent = vec![None; dims.len()];

        let first = solve_layout_with_seed(&input, Some(&seed)).expect("first solve succeeds");
        let first_raw: Vec<[f64; 4]> = dims
            .iter()
            .map(|&(id, _, _)| {
                let r = first.rects[id];
                [r.x0, r.y0, r.x1, r.y1]
            })
            .collect();
        assert!(find_sibling_overlaps(&first_raw, &eff_parent).is_empty());

        for run in 1..40 {
            let next = solve_layout_with_seed(&input, Some(&seed))
                .unwrap_or_else(|e| panic!("run {run} failed: {e}"));
            for &(id, _, _) in &dims {
                let r1 = first.rects[id];
                let r2 = next.rects[id];
                assert_eq!(
                    (
                        r1.x0.to_bits(),
                        r1.y0.to_bits(),
                        r1.x1.to_bits(),
                        r1.y1.to_bits()
                    ),
                    (
                        r2.x0.to_bits(),
                        r2.y0.to_bits(),
                        r2.x1.to_bits(),
                        r2.y1.to_bits()
                    ),
                    "run {run} diverged on `{id}`: {r1:?} vs {r2:?}"
                );
            }
        }
    }

    #[test]
    fn soft_layout_seed_handles_usize_max_ranks_without_overflow_or_panic() {
        use std::collections::BTreeMap;

        use super::{SoftLayoutSeed, SoftSeedDir, solve_layout_with_seed};

        let input = SolverInput {
            nodes: vec![
                node("a", 80.0, 40.0, 1),
                node("b", 80.0, 40.0, 2),
                node("c", 80.0, 40.0, 3),
            ],
            constraints: vec![
                constraint(
                    "b",
                    ConstraintKind::EastOf {
                        target: String::from("a"),
                        gap: 24.0,
                        flush: false,
                    },
                    "b east_of a",
                    2,
                ),
                constraint(
                    "c",
                    ConstraintKind::EastOf {
                        target: String::from("b"),
                        gap: 24.0,
                        flush: false,
                    },
                    "c east_of b",
                    3,
                ),
            ],
            canvas_w: None,
            canvas_h: None,
            canvas_pad: 16.0,
            default_gap: 24.0,
        };

        // Case 1: rank_u == usize::MAX with rank_v == 0 (would overflow rank_u + 1).
        let seed_max_first = SoftLayoutSeed {
            dir: SoftSeedDir::Lr,
            rank_gap: 64.0,
            node_gap: 24.0,
            scopes: vec![(
                None,
                BTreeMap::from([
                    (String::from("a"), (usize::MAX, 0)),
                    (String::from("b"), (0, 0)),
                    (String::from("c"), (usize::MAX, 1)),
                ]),
            )],
        };
        let solved1 = solve_layout_with_seed(&input, Some(&seed_max_first))
            .expect("usize::MAX rank must not panic or wrap");
        assert!(solved1.rects["b"].x0 >= solved1.rects["a"].x1 + 24.0 - 1e-6);
        assert!(solved1.rects["c"].x0 >= solved1.rects["b"].x1 + 24.0 - 1e-6);

        // Case 2: rank_u == usize::MAX - 2, rank_v == usize::MAX (valid intervening range).
        let seed_near_max = SoftLayoutSeed {
            dir: SoftSeedDir::Lr,
            rank_gap: 64.0,
            node_gap: 24.0,
            scopes: vec![(
                None,
                BTreeMap::from([
                    (String::from("a"), (usize::MAX - 2, 0)),
                    (String::from("b"), (usize::MAX - 1, 0)),
                    (String::from("c"), (usize::MAX, 0)),
                ]),
            )],
        };
        let solved2 = solve_layout_with_seed(&input, Some(&seed_near_max))
            .expect("near-usize::MAX ranks must solve cleanly");
        assert!(solved2.rects["b"].x0 >= solved2.rects["a"].x1 + 24.0 - 1e-6);
        assert!(solved2.rects["c"].x0 >= solved2.rects["b"].x1 + 24.0 - 1e-6);
    }
}
