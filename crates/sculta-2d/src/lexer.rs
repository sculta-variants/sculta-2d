//! Lexer for Sculta-Pipe 2D v0.2.

use std::error::Error;
use std::fmt;

use sculta_scene2d::SourceSpan;

/// Exact set of Sub-Turing reserved control-flow/binding keywords rejected in v0.2.
pub const RESERVED_KEYWORDS: &[&str] = &[
    "for", "while", "if", "else", "fn", "def", "let", "mut", "return",
];

/// Lexical token kinds for Sculta-Pipe 2D v0.2.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    /// Identifier (`[A-Za-z_][A-Za-z0-9_]*`).
    Ident(String),
    /// Decoded double-quoted string literal.
    StringLit(String),
    /// Finite floating-point numeric literal.
    Number(f64),
    /// Boolean literal (`true` or `false`).
    Bool(bool),
    /// `=`
    Equals,
    /// `|`
    Pipe,
    /// `->`
    Arrow,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `,`
    Comma,
    /// `.`
    Dot,
    /// One of the 9 reserved Sub-Turing keywords.
    ReservedKeyword(String),
    /// End-of-input sentinel token.
    Eof,
}

/// Token paired with its exact source span.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Classification and payload of this token.
    pub kind: TokenKind,
    /// Exact line/column/byte span in the input source.
    pub span: SourceSpan,
}

/// Lexical analysis error carrying a precise [`SourceSpan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
    /// Human-readable description of the lexical error.
    pub message: String,
    /// Location of the offending construct.
    pub span: SourceSpan,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "lex error at {}:{}: {}",
            self.span.line, self.span.col, self.message
        )
    }
}

impl Error for LexError {}

struct Lexer<'a> {
    source: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    col: u32,
}

impl<'a> Lexer<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            source,
            bytes: source.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek_char(&self) -> Option<char> {
        self.source.get(self.pos..)?.chars().next()
    }

    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_byte_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos.checked_add(offset)?).copied()
    }

    fn span_from(&self, line: u32, col: u32, byte_start: usize) -> SourceSpan {
        SourceSpan {
            line,
            col,
            byte_start,
            byte_end: self.pos,
        }
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        match ch {
            '\r' => {
                self.pos += 1;
                if self.peek_byte() == Some(b'\n') {
                    self.pos += 1;
                }
                self.line += 1;
                self.col = 1;
            }
            '\n' => {
                self.pos += 1;
                self.line += 1;
                self.col = 1;
            }
            _ => {
                self.pos += ch.len_utf8();
                self.col += 1;
            }
        }
        Some(ch)
    }

    fn skip_whitespace_and_comments(&mut self) {
        while let Some(b) = self.peek_byte() {
            match b {
                b' ' | b'\t' | b'\n' | b'\r' => {
                    self.advance_char();
                }
                b'#' => {
                    while let Some(cb) = self.peek_byte() {
                        if cb == b'\n' || cb == b'\r' {
                            break;
                        }
                        self.advance_char();
                    }
                }
                _ => break,
            }
        }
    }

    fn lex_string(&mut self) -> Result<Token, LexError> {
        let start_line = self.line;
        let start_col = self.col;
        let start_pos = self.pos;
        self.advance_char(); // opening '"'

        let mut value = String::new();
        loop {
            let Some(ch) = self.peek_char() else {
                return Err(LexError {
                    message: String::from("unterminated string literal"),
                    span: self.span_from(start_line, start_col, start_pos),
                });
            };
            match ch {
                '"' => {
                    self.advance_char();
                    return Ok(Token {
                        kind: TokenKind::StringLit(value),
                        span: self.span_from(start_line, start_col, start_pos),
                    });
                }
                '\n' | '\r' => {
                    return Err(LexError {
                        message: String::from(
                            "unterminated string literal: raw newline inside string",
                        ),
                        span: self.span_from(start_line, start_col, start_pos),
                    });
                }
                '\\' => {
                    let esc_line = self.line;
                    let esc_col = self.col;
                    let esc_pos = self.pos;
                    self.advance_char(); // '\'
                    let Some(esc) = self.peek_char() else {
                        return Err(LexError {
                            message: String::from("unterminated escape sequence in string literal"),
                            span: self.span_from(esc_line, esc_col, esc_pos),
                        });
                    };
                    match esc {
                        '"' => {
                            self.advance_char();
                            value.push('"');
                        }
                        'n' => {
                            self.advance_char();
                            value.push('\n');
                        }
                        't' => {
                            self.advance_char();
                            value.push('\t');
                        }
                        '\\' => {
                            self.advance_char();
                            value.push('\\');
                        }
                        '\n' | '\r' => {
                            return Err(LexError {
                                message: String::from("raw newline after escape in string literal"),
                                span: self.span_from(esc_line, esc_col, esc_pos),
                            });
                        }
                        other => {
                            self.advance_char();
                            return Err(LexError {
                                message: format!(
                                    "unknown escape sequence '\\{other}' in string literal"
                                ),
                                span: self.span_from(esc_line, esc_col, esc_pos),
                            });
                        }
                    }
                }
                other => {
                    self.advance_char();
                    value.push(other);
                }
            }
        }
    }

    fn lex_number(&mut self) -> Result<Token, LexError> {
        let start_line = self.line;
        let start_col = self.col;
        let start_pos = self.pos;

        if self.peek_byte() == Some(b'-') {
            self.advance_char();
        }

        let mut saw_int_digit = false;
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_digit() {
                saw_int_digit = true;
                self.advance_char();
            } else {
                break;
            }
        }

        if !saw_int_digit {
            return Err(LexError {
                message: String::from("expected digits in numeric literal"),
                span: self.span_from(start_line, start_col, start_pos),
            });
        }

        if self.peek_byte() == Some(b'.') {
            self.advance_char();
            let mut saw_frac_digit = false;
            while let Some(b) = self.peek_byte() {
                if b.is_ascii_digit() {
                    saw_frac_digit = true;
                    self.advance_char();
                } else {
                    break;
                }
            }
            if !saw_frac_digit {
                return Err(LexError {
                    message: String::from("invalid number literal: trailing decimal point"),
                    span: self.span_from(start_line, start_col, start_pos),
                });
            }
        }

        let span = self.span_from(start_line, start_col, start_pos);
        let raw = self.source.get(start_pos..self.pos).unwrap_or("");
        let parsed = raw.parse::<f64>().map_err(|_| LexError {
            message: format!("invalid number literal '{raw}'"),
            span,
        })?;
        if !parsed.is_finite() {
            return Err(LexError {
                message: format!("number literal '{raw}' is not finite"),
                span,
            });
        }
        let normalized = if parsed == 0.0 { 0.0 } else { parsed };
        Ok(Token {
            kind: TokenKind::Number(normalized),
            span,
        })
    }

    fn lex_ident_or_keyword(&mut self) -> Token {
        let start_line = self.line;
        let start_col = self.col;
        let start_pos = self.pos;

        while let Some(b) = self.peek_byte() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.advance_char();
            } else {
                break;
            }
        }

        let span = self.span_from(start_line, start_col, start_pos);
        let text = self.source.get(start_pos..self.pos).unwrap_or("");
        let kind = match text {
            "true" => TokenKind::Bool(true),
            "false" => TokenKind::Bool(false),
            kw if RESERVED_KEYWORDS.contains(&kw) => TokenKind::ReservedKeyword(kw.to_owned()),
            ident => TokenKind::Ident(ident.to_owned()),
        };
        Token { kind, span }
    }

    fn tokenize(mut self) -> Result<Vec<Token>, LexError> {
        let mut tokens = Vec::new();
        loop {
            self.skip_whitespace_and_comments();
            if self.is_eof() {
                tokens.push(Token {
                    kind: TokenKind::Eof,
                    span: SourceSpan {
                        line: self.line,
                        col: self.col,
                        byte_start: self.pos,
                        byte_end: self.pos,
                    },
                });
                return Ok(tokens);
            }

            let start_line = self.line;
            let start_col = self.col;
            let start_pos = self.pos;

            let Some(ch) = self.peek_char() else {
                continue;
            };

            let token = match ch {
                '=' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::Equals,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                '|' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::Pipe,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                '(' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::LParen,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                ')' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::RParen,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                '{' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::LBrace,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                '}' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::RBrace,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                '[' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::LBracket,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                ']' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::RBracket,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                ',' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::Comma,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                '.' => {
                    self.advance_char();
                    Token {
                        kind: TokenKind::Dot,
                        span: self.span_from(start_line, start_col, start_pos),
                    }
                }
                '-' => match self.peek_byte_at(1) {
                    Some(b'>') => {
                        self.advance_char();
                        self.advance_char();
                        Token {
                            kind: TokenKind::Arrow,
                            span: self.span_from(start_line, start_col, start_pos),
                        }
                    }
                    Some(b) if b.is_ascii_digit() => self.lex_number()?,
                    _ => {
                        self.advance_char();
                        return Err(LexError {
                            message: String::from(
                                "unexpected '-'; expected '->' or numeric literal",
                            ),
                            span: self.span_from(start_line, start_col, start_pos),
                        });
                    }
                },
                '"' => self.lex_string()?,
                c if c.is_ascii_digit() => self.lex_number()?,
                c if c.is_ascii_alphabetic() || c == '_' => self.lex_ident_or_keyword(),
                other => {
                    self.advance_char();
                    return Err(LexError {
                        message: format!("unexpected character '{other}'"),
                        span: self.span_from(start_line, start_col, start_pos),
                    });
                }
            };
            tokens.push(token);
        }
    }
}

/// Tokenizes a Sculta-Pipe 2D v0.2 source document into a [`Token`] stream ending with [`TokenKind::Eof`].
pub fn tokenize(source: &str) -> Result<Vec<Token>, LexError> {
    Lexer::new(source).tokenize()
}

#[cfg(test)]
mod tests {
    use super::{LexError, RESERVED_KEYWORDS, Token, TokenKind, tokenize};

    fn must_lex(src: &str) -> Vec<Token> {
        tokenize(src).expect("expected valid lexical input")
    }

    fn must_fail(src: &str) -> LexError {
        tokenize(src).expect_err("expected lex error")
    }

    #[test]
    fn tokenizes_basic_syntax_and_comments() {
        let src = "# header comment\npack(\"figure\")\na = box(\"API\", w=120, h=-4.5, ok=true, no=false) | east_of(b)\narrow(a.east -> b.west)\n";
        let tokens = must_lex(src);
        let kinds: Vec<TokenKind> = tokens.into_iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::Ident(String::from("pack")),
                TokenKind::LParen,
                TokenKind::StringLit(String::from("figure")),
                TokenKind::RParen,
                TokenKind::Ident(String::from("a")),
                TokenKind::Equals,
                TokenKind::Ident(String::from("box")),
                TokenKind::LParen,
                TokenKind::StringLit(String::from("API")),
                TokenKind::Comma,
                TokenKind::Ident(String::from("w")),
                TokenKind::Equals,
                TokenKind::Number(120.0),
                TokenKind::Comma,
                TokenKind::Ident(String::from("h")),
                TokenKind::Equals,
                TokenKind::Number(-4.5),
                TokenKind::Comma,
                TokenKind::Ident(String::from("ok")),
                TokenKind::Equals,
                TokenKind::Bool(true),
                TokenKind::Comma,
                TokenKind::Ident(String::from("no")),
                TokenKind::Equals,
                TokenKind::Bool(false),
                TokenKind::RParen,
                TokenKind::Pipe,
                TokenKind::Ident(String::from("east_of")),
                TokenKind::LParen,
                TokenKind::Ident(String::from("b")),
                TokenKind::RParen,
                TokenKind::Ident(String::from("arrow")),
                TokenKind::LParen,
                TokenKind::Ident(String::from("a")),
                TokenKind::Dot,
                TokenKind::Ident(String::from("east")),
                TokenKind::Arrow,
                TokenKind::Ident(String::from("b")),
                TokenKind::Dot,
                TokenKind::Ident(String::from("west")),
                TokenKind::RParen,
                TokenKind::Eof,
            ]
        );
    }

    #[test]
    fn recognizes_all_nine_reserved_keywords() {
        assert_eq!(RESERVED_KEYWORDS.len(), 9);
        for kw in RESERVED_KEYWORDS {
            let tokens = must_lex(kw);
            assert_eq!(tokens[0].kind, TokenKind::ReservedKeyword((*kw).to_owned()));
        }
    }

    #[test]
    fn tracks_spans_across_lf_crlf_and_lone_cr() {
        let src = "a\nb\r\nc\rd";
        let tokens = must_lex(src);
        assert_eq!(tokens.len(), 5);

        assert_eq!(tokens[0].span.line, 1);
        assert_eq!(tokens[0].span.col, 1);
        assert_eq!(
            &src[tokens[0].span.byte_start..tokens[0].span.byte_end],
            "a"
        );

        assert_eq!(tokens[1].span.line, 2);
        assert_eq!(tokens[1].span.col, 1);
        assert_eq!(
            &src[tokens[1].span.byte_start..tokens[1].span.byte_end],
            "b"
        );

        assert_eq!(tokens[2].span.line, 3);
        assert_eq!(tokens[2].span.col, 1);
        assert_eq!(
            &src[tokens[2].span.byte_start..tokens[2].span.byte_end],
            "c"
        );

        assert_eq!(tokens[3].span.line, 4);
        assert_eq!(tokens[3].span.col, 1);
        assert_eq!(
            &src[tokens[3].span.byte_start..tokens[3].span.byte_end],
            "d"
        );

        assert_eq!(tokens[4].kind, TokenKind::Eof);
        assert_eq!(tokens[4].span.line, 4);
        assert_eq!(tokens[4].span.col, 2);
        assert_eq!(tokens[4].span.byte_start, src.len());
    }

    #[test]
    fn tracks_char_columns_for_utf8_strings() {
        let src = "\"héllo\" x";
        let tokens = must_lex(src);
        assert_eq!(tokens[0].span.col, 1);
        assert_eq!(tokens[1].span.col, 9);
        assert_eq!(tokens[1].span.byte_start, "\"héllo\" ".len());
    }

    #[test]
    fn decodes_valid_string_escapes() {
        let src = r#""a\"b\nc\td\\f""#;
        let tokens = must_lex(src);
        assert_eq!(
            tokens[0].kind,
            TokenKind::StringLit(String::from("a\"b\nc\td\\f"))
        );
    }

    #[test]
    fn rejects_invalid_strings_and_numbers() {
        let err = must_fail(r#""a\rb""#);
        assert!(err.message.contains("unknown escape"));

        let err = must_fail(r#""bad\x""#);
        assert!(err.message.contains("unknown escape"));

        let err = must_fail("\"unterminated");
        assert!(err.message.contains("unterminated"));

        let err = must_fail("\"line\nbreak\"");
        assert!(err.message.contains("newline"));

        let err = must_fail("\"cr\rbreak\"");
        assert!(err.message.contains("newline"));

        let err = must_fail("12.");
        assert!(err.message.contains("trailing decimal"));

        let err = must_fail("-");
        assert!(err.message.contains("unexpected '-'"));

        let err = must_fail("- x");
        assert!(err.message.contains("unexpected '-'"));

        let overflow = format!("1{}", "0".repeat(400));
        let err = must_fail(&overflow);
        assert!(err.message.contains("not finite"));
    }

    #[test]
    fn comment_stops_at_lone_cr() {
        let tokens = must_lex("# comment\rx");
        assert_eq!(tokens[0].kind, TokenKind::Ident(String::from("x")));
        assert_eq!(tokens[0].span.line, 2);
        assert_eq!(tokens[0].span.col, 1);
    }

    #[test]
    fn lexes_negative_numeric_literals_arrow_and_rejects_bare_minus() {
        let src = "[-12.5, -0.5, -42, -0, -0.0] a -> b";
        let tokens = must_lex(src);
        let kinds: Vec<TokenKind> = tokens.into_iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::LBracket,
                TokenKind::Number(-12.5),
                TokenKind::Comma,
                TokenKind::Number(-0.5),
                TokenKind::Comma,
                TokenKind::Number(-42.0),
                TokenKind::Comma,
                TokenKind::Number(0.0),
                TokenKind::Comma,
                TokenKind::Number(0.0),
                TokenKind::RBracket,
                TokenKind::Ident(String::from("a")),
                TokenKind::Arrow,
                TokenKind::Ident(String::from("b")),
                TokenKind::Eof,
            ]
        );

        assert!(must_fail("-").message.contains("unexpected '-'"));
        assert!(must_fail("- ").message.contains("unexpected '-'"));
        assert!(must_fail("-.5").message.contains("unexpected '-'"));
        assert!(must_fail("-a").message.contains("unexpected '-'"));
    }
}
