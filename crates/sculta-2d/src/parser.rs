//! LL(1) recursive-descent parser for Sculta-Pipe 2D v0.2.

use std::error::Error;
use std::fmt;

use sculta_scene2d::SourceSpan;

use crate::ast::{
    Arg, Decl, Directive, EdgeStmt, Endpoint, ItemStmt, PipeCall, Program, Stmt, Value,
};
use crate::lexer::{LexError, Token, TokenKind, tokenize};

/// Maximum permitted nesting depth for `{ ... }` container blocks.
const MAX_BLOCK_DEPTH: usize = 32;
/// Maximum permitted nesting depth for `[ ... ]` list literals.
const MAX_LIST_DEPTH: usize = 8;

/// Syntax error returned by [`parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// Human-readable description of the syntax error.
    pub message: String,
    /// Location of the offending token or construct.
    pub span: SourceSpan,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "parse error at {}:{}: {}",
            self.span.line, self.span.col, self.message
        )
    }
}

impl Error for ParseError {}

impl From<LexError> for ParseError {
    fn from(err: LexError) -> Self {
        Self {
            message: err.message,
            span: err.span,
        }
    }
}

fn span_union(start: SourceSpan, end: SourceSpan) -> SourceSpan {
    SourceSpan {
        line: start.line,
        col: start.col,
        byte_start: start.byte_start,
        byte_end: end.byte_end,
    }
}

fn reserved_keyword_error(kw: &str, span: SourceSpan) -> ParseError {
    ParseError {
        message: format!(
            "Sub-Turing violation: reserved keyword '{kw}' is not allowed in Sculta-Pipe 2D v0.2"
        ),
        span,
    }
}

fn describe_token(kind: &TokenKind) -> String {
    match kind {
        TokenKind::Ident(s) => format!("identifier '{s}'"),
        TokenKind::StringLit(_) => String::from("string literal"),
        TokenKind::Number(n) => format!("number '{n}'"),
        TokenKind::Bool(b) => format!("boolean '{b}'"),
        TokenKind::Equals => String::from("'='"),
        TokenKind::Pipe => String::from("'|'"),
        TokenKind::Arrow => String::from("'->'"),
        TokenKind::LParen => String::from("'('"),
        TokenKind::RParen => String::from("')'"),
        TokenKind::LBrace => String::from("'{'"),
        TokenKind::RBrace => String::from("'}'"),
        TokenKind::LBracket => String::from("'['"),
        TokenKind::RBracket => String::from("']'"),
        TokenKind::Comma => String::from("','"),
        TokenKind::Dot => String::from("'.'"),
        TokenKind::ReservedKeyword(kw) => format!("reserved keyword '{kw}'"),
        TokenKind::Eof => String::from("end of input"),
    }
}

struct Parser<'a> {
    source: &'a str,
    tokens: Vec<Token>,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(source: &'a str, tokens: Vec<Token>) -> Self {
        Self {
            source,
            tokens,
            pos: 0,
        }
    }

    fn current(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .unwrap_or_else(|| unreachable!("tokenize always appends Eof"))
    }

    fn advance(&mut self) -> Token {
        let tok = self.current().clone();
        if !matches!(tok.kind, TokenKind::Eof) {
            self.pos += 1;
        }
        tok
    }

    fn snippet(&self, start: SourceSpan, end: SourceSpan) -> String {
        self.source
            .get(start.byte_start..end.byte_end)
            .unwrap_or("")
            .trim()
            .to_owned()
    }

    fn ensure_not_reserved(&self, tok: &Token) -> Result<(), ParseError> {
        if let TokenKind::ReservedKeyword(kw) = &tok.kind {
            Err(reserved_keyword_error(kw, tok.span))
        } else {
            Ok(())
        }
    }

    fn expect_ident(&mut self, expected: &str) -> Result<(String, SourceSpan), ParseError> {
        let tok = self.current().clone();
        self.ensure_not_reserved(&tok)?;
        if let TokenKind::Ident(name) = tok.kind {
            self.advance();
            Ok((name, tok.span))
        } else {
            Err(ParseError {
                message: format!("expected {expected}, found {}", describe_token(&tok.kind)),
                span: tok.span,
            })
        }
    }

    fn expect_kind(&mut self, want: &TokenKind, label: &str) -> Result<SourceSpan, ParseError> {
        let tok = self.current().clone();
        self.ensure_not_reserved(&tok)?;
        if &tok.kind == want {
            self.advance();
            Ok(tok.span)
        } else {
            Err(ParseError {
                message: format!("expected {label}, found {}", describe_token(&tok.kind)),
                span: tok.span,
            })
        }
    }

    fn parse_program(&mut self) -> Result<Program, ParseError> {
        let mut stmts = Vec::new();
        while !matches!(self.current().kind, TokenKind::Eof) {
            stmts.push(self.parse_stmt(0)?);
        }
        Ok(Program { stmts })
    }

    fn parse_stmt(&mut self, block_depth: usize) -> Result<Stmt, ParseError> {
        let cur = self.current().clone();
        self.ensure_not_reserved(&cur)?;

        let TokenKind::Ident(head) = cur.kind else {
            return Err(ParseError {
                message: format!(
                    "expected statement starting with identifier, found {}",
                    describe_token(&cur.kind)
                ),
                span: cur.span,
            });
        };
        let start_span = cur.span;
        self.advance();

        let next = self.current().clone();
        self.ensure_not_reserved(&next)?;

        match next.kind {
            TokenKind::Equals => Ok(Stmt::Decl(self.parse_decl_rest(
                head,
                start_span,
                block_depth,
            )?)),
            TokenKind::LParen => match head.as_str() {
                "pack" | "units" | "theme" | "canvas" | "layout" => Ok(Stmt::Directive(
                    self.parse_directive_rest(head, start_span)?,
                )),
                "route" | "arrow" | "flow" | "flow_link" => {
                    Ok(Stmt::Edge(self.parse_edge_stmt_rest(head, start_span)?))
                }
                _ => Ok(Stmt::Item(self.parse_item_stmt_rest(head, start_span)?)),
            },
            _ => Err(ParseError {
                message: format!(
                    "expected '=' or '(' after identifier '{head}', found {}",
                    describe_token(&next.kind)
                ),
                span: next.span,
            }),
        }
    }

    fn parse_directive_rest(
        &mut self,
        name: String,
        start_span: SourceSpan,
    ) -> Result<Directive, ParseError> {
        let (args, end_span) = self.parse_paren_arg_list()?;
        Ok(Directive {
            name,
            args,
            span: span_union(start_span, end_span),
            statement: self.snippet(start_span, end_span),
        })
    }

    fn parse_decl_rest(
        &mut self,
        id: String,
        start_span: SourceSpan,
        block_depth: usize,
    ) -> Result<Decl, ParseError> {
        self.expect_kind(&TokenKind::Equals, "'='")?;
        let (callee, _) = self.expect_ident("entity constructor name")?;
        let (args, mut end_span) = self.parse_paren_arg_list()?;
        let pipes = self.parse_pipe_chain()?;
        if let Some(last) = pipes.last() {
            end_span = last.span;
        }

        let mut children = Vec::new();
        let mut has_body = false;
        if matches!(self.current().kind, TokenKind::LBrace) {
            if block_depth >= MAX_BLOCK_DEPTH {
                return Err(ParseError {
                    message: format!("maximum block nesting depth of {MAX_BLOCK_DEPTH} exceeded"),
                    span: self.current().span,
                });
            }
            has_body = true;
            self.advance(); // '{'
            loop {
                let tok = self.current().clone();
                self.ensure_not_reserved(&tok)?;
                match tok.kind {
                    TokenKind::RBrace => {
                        end_span = self.advance().span;
                        break;
                    }
                    TokenKind::Eof => {
                        return Err(ParseError {
                            message: String::from("unterminated '{' block; expected '}'"),
                            span: tok.span,
                        });
                    }
                    _ => children.push(self.parse_stmt(block_depth + 1)?),
                }
            }
        }

        Ok(Decl {
            id,
            callee,
            args,
            pipes,
            children,
            has_body,
            span: span_union(start_span, end_span),
            statement: self.snippet(start_span, end_span),
        })
    }

    fn parse_item_stmt_rest(
        &mut self,
        callee: String,
        start_span: SourceSpan,
    ) -> Result<ItemStmt, ParseError> {
        let (args, mut end_span) = self.parse_paren_arg_list()?;
        let pipes = self.parse_pipe_chain()?;
        if let Some(last) = pipes.last() {
            end_span = last.span;
        }
        Ok(ItemStmt {
            callee,
            args,
            pipes,
            span: span_union(start_span, end_span),
            statement: self.snippet(start_span, end_span),
        })
    }

    fn parse_pipe_chain(&mut self) -> Result<Vec<PipeCall>, ParseError> {
        let mut pipes = Vec::new();
        while matches!(self.current().kind, TokenKind::Pipe) {
            let pipe_span = self.advance().span;
            let (name, _) = self.expect_ident("pipe constraint name")?;
            let (args, end_span) = self.parse_paren_arg_list()?;
            pipes.push(PipeCall {
                name,
                args,
                span: span_union(pipe_span, end_span),
                statement: self.snippet(pipe_span, end_span),
            });
        }
        Ok(pipes)
    }

    fn parse_edge_stmt_rest(
        &mut self,
        callee: String,
        start_span: SourceSpan,
    ) -> Result<EdgeStmt, ParseError> {
        self.expect_kind(&TokenKind::LParen, "'('")?;
        let source = self.parse_endpoint()?;
        self.expect_kind(&TokenKind::Arrow, "'->'")?;
        let target = self.parse_endpoint()?;

        let mut named_args = Vec::new();
        while matches!(self.current().kind, TokenKind::Comma) {
            self.advance();
            let (arg_name, arg_start) = self.expect_ident("named edge argument")?;
            self.expect_kind(&TokenKind::Equals, "'='")?;
            let (value, arg_end) = self.parse_value(0)?;
            named_args.push(Arg {
                name: Some(arg_name),
                value,
                span: span_union(arg_start, arg_end),
            });
        }

        let end_span = self.expect_kind(&TokenKind::RParen, "')'")?;
        Ok(EdgeStmt {
            callee,
            source,
            target,
            named_args,
            span: span_union(start_span, end_span),
            statement: self.snippet(start_span, end_span),
        })
    }

    fn parse_endpoint(&mut self) -> Result<Endpoint, ParseError> {
        let (node_id, start_span) = self.expect_ident("endpoint node identifier")?;
        if matches!(self.current().kind, TokenKind::Dot) {
            self.advance();
            let (port, port_span) = self.expect_ident("port name")?;
            Ok(Endpoint {
                node_id,
                port: Some(port),
                span: span_union(start_span, port_span),
            })
        } else {
            Ok(Endpoint {
                node_id,
                port: None,
                span: start_span,
            })
        }
    }

    fn parse_paren_arg_list(&mut self) -> Result<(Vec<Arg>, SourceSpan), ParseError> {
        self.expect_kind(&TokenKind::LParen, "'('")?;
        let mut args = Vec::new();

        if matches!(self.current().kind, TokenKind::RParen) {
            let end_span = self.advance().span;
            return Ok((args, end_span));
        }

        loop {
            let cur = self.current().clone();
            self.ensure_not_reserved(&cur)?;

            let arg = if let TokenKind::Ident(ident) = cur.kind {
                let start_span = cur.span;
                self.advance();
                if matches!(self.current().kind, TokenKind::Equals) {
                    self.advance();
                    let (value, arg_end) = self.parse_value(0)?;
                    Arg {
                        name: Some(ident),
                        value,
                        span: span_union(start_span, arg_end),
                    }
                } else if matches!(self.current().kind, TokenKind::Dot) {
                    self.advance();
                    let (port, port_span) = self.expect_ident("port name")?;
                    let span = span_union(start_span, port_span);
                    Arg {
                        name: None,
                        value: Value::PortRef(Endpoint {
                            node_id: ident,
                            port: Some(port),
                            span,
                        }),
                        span,
                    }
                } else {
                    Arg {
                        name: None,
                        value: Value::Ident(ident),
                        span: start_span,
                    }
                }
            } else {
                let (value, span) = self.parse_value(0)?;
                Arg {
                    name: None,
                    value,
                    span,
                }
            };
            args.push(arg);

            if matches!(self.current().kind, TokenKind::Comma) {
                self.advance();
                if matches!(self.current().kind, TokenKind::RParen) {
                    break;
                }
            } else {
                break;
            }
        }

        let end_span = self.expect_kind(&TokenKind::RParen, "')'")?;
        Ok((args, end_span))
    }

    fn parse_value(&mut self, list_depth: usize) -> Result<(Value, SourceSpan), ParseError> {
        let tok = self.current().clone();
        self.ensure_not_reserved(&tok)?;

        match tok.kind {
            TokenKind::StringLit(s) => {
                self.advance();
                Ok((Value::Str(s), tok.span))
            }
            TokenKind::Number(n) => {
                self.advance();
                Ok((Value::Number(n), tok.span))
            }
            TokenKind::Bool(b) => {
                self.advance();
                Ok((Value::Bool(b), tok.span))
            }
            TokenKind::Ident(id) => {
                self.advance();
                if matches!(self.current().kind, TokenKind::Dot) {
                    self.advance();
                    let (port, port_span) = self.expect_ident("port name")?;
                    let span = span_union(tok.span, port_span);
                    Ok((
                        Value::PortRef(Endpoint {
                            node_id: id,
                            port: Some(port),
                            span,
                        }),
                        span,
                    ))
                } else {
                    Ok((Value::Ident(id), tok.span))
                }
            }
            TokenKind::LBracket => {
                if list_depth >= MAX_LIST_DEPTH {
                    return Err(ParseError {
                        message: format!("maximum list nesting depth of {MAX_LIST_DEPTH} exceeded"),
                        span: tok.span,
                    });
                }
                let start_span = self.advance().span;
                let mut items = Vec::new();
                if matches!(self.current().kind, TokenKind::RBracket) {
                    let end_span = self.advance().span;
                    return Ok((Value::List(items), span_union(start_span, end_span)));
                }
                loop {
                    let (item, _) = self.parse_value(list_depth + 1)?;
                    items.push(item);
                    if matches!(self.current().kind, TokenKind::Comma) {
                        self.advance();
                        if matches!(self.current().kind, TokenKind::RBracket) {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                let end_span = self.expect_kind(&TokenKind::RBracket, "']'")?;
                Ok((Value::List(items), span_union(start_span, end_span)))
            }
            other => Err(ParseError {
                message: format!("expected value, found {}", describe_token(&other)),
                span: tok.span,
            }),
        }
    }
}

/// Lexes and parses a Sculta-Pipe 2D v0.2 source document into a [`Program`].
pub fn parse(source: &str) -> Result<Program, ParseError> {
    let tokens = tokenize(source)?;
    Parser::new(source, tokens).parse_program()
}

#[cfg(test)]
mod tests {
    use super::{MAX_BLOCK_DEPTH, MAX_LIST_DEPTH, ParseError, parse};
    use crate::ast::{Stmt, Value};
    use crate::lexer::RESERVED_KEYWORDS;

    fn must_fail(src: &str) -> ParseError {
        parse(src).expect_err("expected parse error")
    }

    #[test]
    fn parses_complete_program_with_trailing_commas_and_snippets() {
        let src = r#"
pack("figure")
units("px")
theme("clean-light")
canvas(w=800, h=400, pad=24,)

core = zone("Core", pad=16,) {
    api = box("API", ports=[east, west,],) | align_y(worker)
    worker = node("Worker",) | east_of(api, gap=40,)
}

callout("Watch latency",) | north_of(core, gap=12,)
route(api.east -> worker.west, role="flow", label="jobs")
"#;
        let prog = parse(src).expect("expected valid program");
        assert_eq!(prog.stmts.len(), 7);

        let Stmt::Decl(core) = &prog.stmts[4] else {
            panic!("expected core zone declaration");
        };
        assert_eq!(core.id, "core");
        assert_eq!(core.callee, "zone");
        assert_eq!(core.children.len(), 2);
        assert!(core.statement.starts_with("core = zone("));
        assert!(core.statement.ends_with('}'));

        let Stmt::Decl(api) = &core.children[0] else {
            panic!("expected api decl");
        };
        assert_eq!(api.pipes.len(), 1);
        assert_eq!(api.pipes[0].statement, "| align_y(worker)");

        let Stmt::Item(co) = &prog.stmts[5] else {
            panic!("expected item stmt for callout");
        };
        assert_eq!(co.callee, "callout");
        assert_eq!(co.pipes.len(), 1);
        assert_eq!(
            co.statement,
            r#"callout("Watch latency",) | north_of(core, gap=12,)"#
        );

        let Stmt::Edge(edge) = &prog.stmts[6] else {
            panic!("expected edge stmt");
        };
        assert_eq!(edge.callee, "route");
        assert_eq!(edge.source.node_id, "api");
        assert_eq!(edge.source.port.as_deref(), Some("east"));
        assert_eq!(edge.target.node_id, "worker");
        assert_eq!(edge.target.port.as_deref(), Some("west"));
        assert_eq!(edge.named_args.len(), 2);
    }

    #[test]
    fn rejects_all_reserved_keywords_with_sub_turing_message() {
        for kw in RESERVED_KEYWORDS {
            let err_stmt = must_fail(&format!("{kw}(x)"));
            assert!(
                err_stmt.message.contains("Sub-Turing") && err_stmt.message.contains(kw),
                "unexpected error for stmt '{kw}': {}",
                err_stmt.message
            );

            let err_arg = must_fail(&format!("a = box({kw})"));
            assert!(
                err_arg.message.contains("Sub-Turing") && err_arg.message.contains(kw),
                "unexpected error for arg '{kw}': {}",
                err_arg.message
            );

            let err_pipe = must_fail(&format!("a = box(\"x\") | {kw}(b)"));
            assert!(
                err_pipe.message.contains("Sub-Turing") && err_pipe.message.contains(kw),
                "unexpected error for pipe '{kw}': {}",
                err_pipe.message
            );
        }
    }

    #[test]
    fn parses_generalized_v02_items_containers_edges_port_refs_and_negatives() {
        let src = r#"
pack("plan")
lab = room("Lab", w=4.5, h=3.2) {
    desk = fixture("Bench", x=0.5, y=-0.25)
}
door(between=[lab, hall], width=0.9)
dim(lab.north_wall, label="4.50 m", offset=-12.5)
dim_linear(from=p.bore_a, to=p.bore_b, offset=-8)
flow(api.east -> db.west, protocol="tls", encrypted=true)
flow_link(login.south -> home.north, label="submit")
"#;
        let prog = parse(src).expect("v0.2 generalized constructs should parse");
        assert_eq!(prog.stmts.len(), 7);

        let Stmt::Decl(lab) = &prog.stmts[1] else {
            panic!("expected room decl");
        };
        assert_eq!(lab.callee, "room");
        assert!(lab.has_body);
        assert_eq!(lab.children.len(), 1);

        let Stmt::Item(door) = &prog.stmts[2] else {
            panic!("expected door item");
        };
        assert_eq!(door.callee, "door");

        let Stmt::Item(dim) = &prog.stmts[3] else {
            panic!("expected dim item");
        };
        assert_eq!(dim.callee, "dim");
        match &dim.args[0].value {
            Value::PortRef(ep) => {
                assert_eq!(ep.node_id, "lab");
                assert_eq!(ep.port.as_deref(), Some("north_wall"));
            }
            other => panic!("expected PortRef, got {other:?}"),
        }
        assert_eq!(dim.args[2].value, Value::Number(-12.5));

        let Stmt::Item(dim_lin) = &prog.stmts[4] else {
            panic!("expected dim_linear item");
        };
        assert!(matches!(
            &dim_lin.args[0].value,
            Value::PortRef(ep) if ep.node_id == "p" && ep.port.as_deref() == Some("bore_a")
        ));
        assert!(matches!(
            &dim_lin.args[1].value,
            Value::PortRef(ep) if ep.node_id == "p" && ep.port.as_deref() == Some("bore_b")
        ));

        let Stmt::Edge(flow) = &prog.stmts[5] else {
            panic!("expected flow edge");
        };
        assert_eq!(flow.callee, "flow");

        let Stmt::Edge(link) = &prog.stmts[6] else {
            panic!("expected flow_link edge");
        };
        assert_eq!(link.callee, "flow_link");

        // Booleans and reserved keywords remain guarded even with dot syntax.
        assert!(must_fail("dim(true.port)").message.contains("expected"));
        assert!(must_fail("dim(a.for)").message.contains("Sub-Turing"));
        assert!(
            must_fail("flow(a->b,)")
                .message
                .contains("named edge argument")
        );
        assert!(
            must_fail("flow_link(a->b,)")
                .message
                .contains("named edge argument")
        );
    }

    #[test]
    fn enforces_max_block_nesting_depth() {
        let mut ok_src = String::new();
        for i in 0..MAX_BLOCK_DEPTH {
            ok_src.push_str(&format!("z{i} = zone(\"Z{i}\") {{ "));
        }
        ok_src.push_str("leaf = box(\"L\")");
        for _ in 0..MAX_BLOCK_DEPTH {
            ok_src.push_str(" }");
        }
        assert!(parse(&ok_src).is_ok());

        let mut too_deep = String::new();
        for i in 0..=MAX_BLOCK_DEPTH {
            too_deep.push_str(&format!("z{i} = zone(\"Z{i}\") {{ "));
        }
        for _ in 0..=MAX_BLOCK_DEPTH {
            too_deep.push_str(" }");
        }
        let err = must_fail(&too_deep);
        assert!(err.message.contains("nesting depth"));
    }

    #[test]
    fn enforces_max_list_nesting_depth() {
        let ok_list = format!(
            "a = box(\"A\", ports={}east{})",
            "[".repeat(MAX_LIST_DEPTH),
            "]".repeat(MAX_LIST_DEPTH)
        );
        let prog = parse(&ok_list).expect("depth at cap should parse");
        let Stmt::Decl(d) = &prog.stmts[0] else {
            panic!("expected decl");
        };
        assert!(matches!(d.args[1].value, Value::List(_)));

        let too_deep = format!(
            "a = box(\"A\", ports={}east{})",
            "[".repeat(MAX_LIST_DEPTH + 1),
            "]".repeat(MAX_LIST_DEPTH + 1)
        );
        let err = must_fail(&too_deep);
        assert!(err.message.contains("list nesting depth"));
    }

    #[test]
    fn rejects_trailing_comma_in_edge_statement() {
        let err = must_fail("route(a->b,)");
        assert!(
            err.message.contains("named edge argument"),
            "unexpected error for trailing comma: {}",
            err.message
        );

        let err = must_fail(r#"route(a->b, label="x",)"#);
        assert!(
            err.message.contains("named edge argument"),
            "unexpected error for trailing comma after named arg: {}",
            err.message
        );
    }

    #[test]
    fn parses_left_factored_callout_and_ident_args() {
        let prog = parse(
            r#"
callout = box(lbl)
callout("Note", dashed=true)
"#,
        )
        .expect("left-factored LL(1) constructs should parse");
        assert_eq!(prog.stmts.len(), 2);
        assert!(matches!(&prog.stmts[0], Stmt::Decl(d) if d.id == "callout"));
        assert!(matches!(&prog.stmts[1], Stmt::Item(it) if it.callee == "callout"));
        if let Stmt::Decl(d) = &prog.stmts[0] {
            assert_eq!(d.args.len(), 1);
            assert!(d.args[0].name.is_none());
            assert_eq!(d.args[0].value, Value::Ident(String::from("lbl")));
        }
    }

    #[test]
    fn parses_layout_directive_forms() {
        let prog = parse(
            r#"
layout("layered", dir="tb", rank_gap=96, node_gap=40)
layout("manual")
"#,
        )
        .expect("layout directives should parse");
        assert_eq!(prog.stmts.len(), 2);

        let Stmt::Directive(full) = &prog.stmts[0] else {
            panic!("expected layout directive");
        };
        assert_eq!(full.name, "layout");
        assert_eq!(full.args.len(), 4);
        assert!(full.args[0].name.is_none());
        assert_eq!(full.args[0].value, Value::Str(String::from("layered")));
        assert_eq!(full.args[1].name.as_deref(), Some("dir"));
        assert_eq!(full.args[1].value, Value::Str(String::from("tb")));
        assert_eq!(full.args[2].name.as_deref(), Some("rank_gap"));
        assert_eq!(full.args[2].value, Value::Number(96.0));
        assert_eq!(full.args[3].name.as_deref(), Some("node_gap"));
        assert_eq!(full.args[3].value, Value::Number(40.0));

        let Stmt::Directive(bare) = &prog.stmts[1] else {
            panic!("expected bare layout directive");
        };
        assert_eq!(bare.name, "layout");
        assert_eq!(bare.args.len(), 1);
        assert!(bare.args[0].name.is_none());
        assert_eq!(bare.args[0].value, Value::Str(String::from("manual")));
    }
}
