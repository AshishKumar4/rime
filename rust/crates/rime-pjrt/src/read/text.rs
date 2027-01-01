//! MLIR text in the generic form: every operation as its quoted name, operands, properties, regions, attributes
//! and type. `mlir-opt --mlir-print-op-generic` writes it, and it is what attributes and types that have no
//! bytecode of their own are stored as. The shorter forms dialects invent for themselves are refused.

use std::collections::HashMap;

use super::{Attr, AttrId, Block, BlockId, Dense, Malformed, Module, Op, OpId, Type, TypeId, ValueId, element_bits, scalar_integer};

pub(super) fn read(text: &str) -> Result<Module, Malformed> {
    let mut module = Module::default();
    Parser::new(text, &mut module)?.module()?;
    Ok(module)
}

/// Parses a single standalone MLIR attribute from text (such as a stringified `#sdy.sharding`
/// or `#sdy.sharding_per_value` carried inside `mhlo.frontend_attributes`).
pub(crate) fn parse_attr(text: &str) -> Result<(Module, AttrId), Malformed> {
    let mut module = Module::default();
    let mut parser = Parser::new(text, &mut module)?;
    let attr = parser.attr()?;
    if parser.token != Token::End {
        return parser.error("end of attribute");
    }
    Ok((module, attr))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Token<'t> {
    /// A name, a keyword, or a type such as `f32`.
    Word(&'t str),
    /// `%0`, `%2:3`, `%2#1`: without the `%`.
    Value(&'t str),
    Block(&'t str),
    /// `@main` or `@"main"`: without the `@`, and with the quotes.
    Symbol(&'t str),
    /// `#name` or `!name`, with the sign in front.
    Alias(&'t str),
    /// Between its quotes, escapes and all.
    Text(&'t str),
    Number(&'t str),
    Mark(&'t str),
    End,
}

pub(super) struct Parser<'t, 'm> {
    text: &'t str,
    token: Token<'t>,
    /// Where the token starts, and where it ends.
    from: usize,
    at: usize,
    aliases: HashMap<&'t str, Alias>,
    types: HashMap<Type, TypeId>,
    element_types: HashMap<&'t str, TypeId>,
    tensor_cache: HashMap<&'t str, TypeId>,
    module: &'m mut Module,
}

#[derive(Clone, Copy)]
enum Alias {
    Attr(AttrId),
    Type(TypeId),
}

/// An operation whose regions are being read.
struct Open<'t> {
    op: OpId,
    results: Option<(&'t str, usize)>,
    operands: Vec<Used<'t>>,
    /// The block it is in, and how many names were defined before it.
    block: BlockId,
    defined: usize,
}

/// A value by its name, and which of the results of that name.
type Used<'t> = (&'t str, usize);

/// The values that can be named.
#[derive(Default)]
struct Names<'t> {
    values: HashMap<Used<'t>, ValueId>,
    /// Every name defined, with what it stood for before.
    defined: Vec<(Used<'t>, Option<ValueId>)>,
}

impl<'t> Names<'t> {
    fn define(&mut self, name: Used<'t>, value: ValueId) {
        let before = self.values.insert(name, value);
        self.defined.push((name, before));
    }

    /// Forgets all but the first `count` definitions: a region ends.
    fn forget(&mut self, count: usize) {
        for (name, before) in self.defined.drain(count..).rev() {
            match before {
                Some(value) => self.values.insert(name, value),
                None => self.values.remove(&name),
            };
        }
    }
}

/// A list attribute not yet closed.
enum Pending {
    Array(Vec<AttrId>),
    /// Its items, the name of the next, and what closes it.
    Dict(Vec<(String, AttrId)>, String, &'static str),
}

const fn is_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'.' | b'-')
}

/// Byte length of the leading prefix of `text` whose bytes satisfy `of` (ASCII-safe boundary).
#[inline]
fn run_len(text: &str, of: impl Fn(u8) -> bool) -> usize {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && of(bytes[i]) {
        i += 1;
    }
    i
}

impl<'t, 'm> Parser<'t, 'm> {
    pub(super) fn new(text: &'t str, module: &'m mut Module) -> Result<Self, Malformed> {
        let mut parser = Self {
            text,
            token: Token::End,
            from: 0,
            at: 0,
            aliases: HashMap::new(),
            types: HashMap::new(),
            element_types: HashMap::new(),
            tensor_cache: HashMap::new(),
            module,
        };
        parser.advance()?;
        Ok(parser)
    }

    fn error<T>(&self, wanted: &str) -> Result<T, Malformed> {
        let line = self.text[..self.from].matches('\n').count() + 1;
        let found = match self.token {
            Token::End => "the end".into(),
            _ => format!("`{}`", &self.text[self.from..self.at]),
        };
        Err(Malformed::new(format!("line {line}: {found} where {wanted} is wanted")))
    }

    /// Goes to the next token.
    fn advance(&mut self) -> Result<Token<'t>, Malformed> {
        let last = self.token;
        let bytes = self.text.as_bytes();
        loop {
            while self.at < bytes.len() && bytes[self.at].is_ascii_whitespace() {
                self.at += 1;
            }
            if self.at + 1 < bytes.len() && bytes[self.at] == b'/' && bytes[self.at + 1] == b'/' {
                self.at += 2;
                while self.at < bytes.len() && bytes[self.at] != b'\n' {
                    self.at += 1;
                }
                continue;
            }
            break;
        }
        self.from = self.at;
        let Some(&first) = bytes.get(self.at) else {
            self.token = Token::End;
            return Ok(last);
        };
        let rest = &self.text[self.at..];
        let (len, token) = match first {
            b'%' => {
                let after = &rest[1..];
                let raw = run_len(after, |b| is_name_byte(b) || matches!(b, b'#' | b':'));
                // `%0:2` names two results, but in `%0 : i32` the colon is apart.
                let name = after[..raw].trim_end_matches(':');
                (1 + name.len(), Token::Value(name))
            }
            b'^' => {
                let after = &rest[1..];
                let n = run_len(after, is_name_byte);
                (1 + n, Token::Block(&after[..n]))
            }
            b'@' => {
                let after = &rest[1..];
                if after.starts_with('"') {
                    let quoted = quoted(after).map_or_else(|| self.error("a closing quote"), Ok)?;
                    (1 + quoted.len(), Token::Symbol(quoted))
                } else {
                    let n = run_len(after, is_name_byte);
                    (1 + n, Token::Symbol(&after[..n]))
                }
            }
            b'#' | b'!' => {
                let n = run_len(&rest[1..], is_name_byte);
                if n > 0 {
                    (1 + n, Token::Alias(&rest[..=n]))
                } else {
                    (1, Token::Mark(&rest[..1]))
                }
            }
            b'"' => {
                let quoted = quoted(rest).map_or_else(|| self.error("a closing quote"), Ok)?;
                (quoted.len(), Token::Text(&quoted[1..quoted.len() - 1]))
            }
            b'0'..=b'9' => {
                let n = number(rest);
                (n, Token::Number(&rest[..n]))
            }
            b'-' if bytes.get(self.at + 1).is_some_and(u8::is_ascii_digit) => {
                let n = 1 + number(&rest[1..]);
                (n, Token::Number(&rest[..n]))
            }
            b'-' if bytes.get(self.at + 1) == Some(&b'>') => (2, Token::Mark("->")),
            b':' if bytes.get(self.at + 1) == Some(&b':') => (2, Token::Mark("::")),
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let n = run_len(rest, |b| is_name_byte(b) && b != b'-');
                (n, Token::Word(&rest[..n]))
            }
            b if b.is_ascii() => (1, Token::Mark(&rest[..1])),
            _ => {
                let ch = rest.chars().next().expect("non-empty UTF-8 slice");
                let n = ch.len_utf8();
                (n, Token::Mark(&rest[..n]))
            }
        };
        self.at += len;
        self.token = token;
        Ok(last)
    }

    /// Whether the token is `mark`, which is then passed.
    fn take(&mut self, mark: &str) -> Result<bool, Malformed> {
        let found = self.token == Token::Mark(mark);
        if found {
            self.advance()?;
        }
        Ok(found)
    }

    fn take_word(&mut self, word: &str) -> Result<bool, Malformed> {
        let found = self.token == Token::Word(word);
        if found {
            self.advance()?;
        }
        Ok(found)
    }

    fn expect(&mut self, mark: &str) -> Result<(), Malformed> {
        if self.take(mark)? { Ok(()) } else { self.error(&format!("`{mark}`")) }
    }

    fn word(&mut self, wanted: &str) -> Result<&'t str, Malformed> {
        match self.token {
            Token::Word(word) => self.advance().map(|_| word),
            _ => self.error(wanted),
        }
    }

    fn string(&mut self) -> Result<String, Malformed> {
        match self.token {
            Token::Text(text) => {
                self.advance()?;
                unescaped(text)
            }
            _ => self.error("a string"),
        }
    }

    /// What `item` reads, any number of times between commas up to `close`.
    fn list<T>(
        &mut self,
        close: &str,
        mut item: impl FnMut(&mut Self) -> Result<T, Malformed>,
    ) -> Result<Vec<T>, Malformed> {
        let mut items = Vec::new();
        if self.take(close)? {
            return Ok(items);
        }
        loop {
            items.push(item(self)?);
            if self.take(close)? {
                return Ok(items);
            }
            self.expect(",")?;
        }
    }

    fn integer(&mut self) -> Result<i64, Malformed> {
        let Token::Number(number) = self.token else {
            return self.error("an integer");
        };
        match parse_integer(number) {
            Some(val) => self.advance().map(|_| val),
            None => self.error("an integer of 64 bits"),
        }
    }

    /// Passes everything up to the end of the brackets just opened, whatever is in them.
    fn skip_brackets(&mut self) -> Result<(), Malformed> {
        let mut depth = 1usize;
        while depth > 0 {
            match self.advance()? {
                Token::Mark("<" | "(" | "[" | "{") => depth += 1,
                Token::Mark(">" | ")" | "]" | "}") => depth -= 1,
                Token::End => return self.error("a closing bracket"),
                _ => {}
            }
        }
        Ok(())
    }

    // --- types ----------------------------------------------------------------------------------

    fn type_id(&mut self, ty: Type) -> TypeId {
        *self.types.entry(ty).or_insert_with_key(|ty| {
            self.module.types.push(ty.clone());
            self.module.types.len() - 1
        })
    }

    fn element_type_id(&mut self, name: &'t str) -> TypeId {
        if let Some(&id) = self.element_types.get(name) {
            return id;
        }
        let id = self.type_id(Type::Element(name.into()));
        self.element_types.insert(name, id);
        id
    }

    fn attr_id(&mut self, attr: Attr) -> AttrId {
        self.module.attrs.push(attr);
        self.module.attrs.len() - 1
    }

    /// The type that is all of the text.
    pub(super) fn lone_type(mut self) -> Result<Type, Malformed> {
        let id = self.ty()?;
        if self.token != Token::End { self.error("the end") } else { Ok(self.module.types[id].clone()) }
    }

    fn ty(&mut self) -> Result<TypeId, Malformed> {
        if self.take("(")? {
            let inputs = self.list(")", Self::plain_type)?;
            self.expect("->")?;
            let results = self.types()?;
            return Ok(self.type_id(Type::Function { inputs, results }));
        }
        if self.take_word("tuple")? {
            self.expect("<")?;
            let items = self.list(">", Self::plain_type)?;
            return Ok(self.type_id(Type::Tuple(items)));
        }
        self.plain_type()
    }

    /// One type, or several in brackets.
    fn types(&mut self) -> Result<Vec<TypeId>, Malformed> {
        if self.take("(")? { self.list(")", Self::plain_type) } else { Ok(vec![self.plain_type()?]) }
    }

    /// A type that has no other lists of types inside it, which is all that values have here.
    fn plain_type(&mut self) -> Result<TypeId, Malformed> {
        let name = match self.token {
            Token::Alias(name) if name.starts_with('!') => {
                if let Some(Alias::Type(ty)) = self.aliases.get(name) {
                    let ty = *ty;
                    return self.advance().map(|_| ty);
                }
                self.advance()?;
                if self.take("<")? {
                    self.skip_brackets()?;
                }
                let name = if name == "!stablehlo.token" { "token" } else { &name[1..] };
                return Ok(self.type_id(Type::Other(name.into())));
            }
            Token::Word(name) => name,
            _ => return self.error("a type"),
        };
        if name == "tensor" {
            return self.tensor();
        }
        self.advance()?;
        if name == "complex" {
            self.expect("<")?;
            let part = self.word("an element type")?;
            self.expect(">")?;
            return Ok(self.type_id(Type::Element(format!("complex<{part}>"))));
        }
        if element_bits(name).is_some() {
            return Ok(self.element_type_id(name));
        }
        if self.take("<")? {
            self.skip_brackets()?;
        }
        Ok(self.type_id(Type::Other(name.into())))
    }

    /// `tensor<2x?xf32>`. Its extents run into its element type, so they are read letter by letter.
    fn tensor(&mut self) -> Result<TypeId, Malformed> {
        self.advance()?;
        if self.token != Token::Mark("<") {
            return self.error("`<`");
        }
        let body_start = self.at;
        let bytes = self.text.as_bytes();
        let mut scan = body_start;
        while scan < bytes.len() && (bytes[scan].is_ascii_alphanumeric() || matches!(bytes[scan], b'?' | b'*' | b'_')) {
            scan += 1;
        }
        let simple_key = (scan < bytes.len() && bytes[scan] == b'>').then(|| &self.text[body_start..scan]);
        if let Some(key) = simple_key
            && let Some(&cached) = self.tensor_cache.get(key)
        {
            self.at = scan + 1;
            self.advance()?;
            return Ok(cached);
        }
        let mut dims = Vec::new();
        loop {
            let rest = self.text[self.at..].trim_start();
            self.at = self.text.len() - rest.len();
            let digit_len = run_len(rest, |b| b.is_ascii_digit());
            let digits = &rest[..digit_len];
            let len = if rest.starts_with(['?', '*']) { 1 } else { digit_len };
            if len == 0 || !rest[len..].starts_with('x') {
                break;
            }
            dims.push(match digits {
                "" => None,
                digits => {
                    Some(digits.parse().map_err(|_| Malformed::new(format!("an extent of {digits} is too large")))?)
                }
            });
            self.at += len + 1;
        }
        self.advance()?;
        // No tensor is made of tensors.
        if self.token == Token::Word("tensor") {
            return self.error("an element type");
        }
        let element = self.plain_type()?;
        let encoded = self.take(",")?;
        let bounds = if encoded {
            let attr = self.attr()?;
            self.expect(">")?;
            match &self.module.attrs[attr] {
                Attr::Bounds(bounds) => bounds.clone(),
                _ => Vec::new(),
            }
        } else {
            self.expect(">")?;
            Vec::new()
        };
        let id = self.type_id(Type::Tensor { dims, element, bounds, encoded });
        if let Some(key) = simple_key {
            self.tensor_cache.insert(key, id);
        }
        Ok(id)
    }

    // --- attributes -----------------------------------------------------------------------------

    /// The attribute that is all of the text.
    pub(super) fn lone_attr(mut self) -> Result<Attr, Malformed> {
        let id = self.attr()?;
        if self.token != Token::End { self.error("the end") } else { Ok(self.module.attrs[id].clone()) }
    }

    fn attr(&mut self) -> Result<AttrId, Malformed> {
        let mut pending = Vec::new();
        loop {
            let mut done = if self.take("[")? {
                if !self.take("]")? {
                    pending.push(Pending::Array(Vec::new()));
                    continue;
                }
                self.attr_id(Attr::Array(Vec::new()))
            } else if let Some(close) = self.open_dict()? {
                if self.take(close)? {
                    self.attr_id(Attr::Dict(Vec::new()))
                } else {
                    pending.push(Pending::Dict(Vec::new(), self.key()?, close));
                    if self.take("=")? {
                        continue;
                    }
                    self.attr_id(Attr::Unit)
                }
            } else if matches!(pending.last(), Some(Pending::Dict(_, key, _)) if key == "sub_axis_info")
                && self.token == Token::Mark("(")
            {
                self.sub_axis()?
            } else {
                self.lone()?
            };
            // Every list that ends here is an item of the one around it.
            loop {
                let Some(list) = pending.last_mut() else {
                    return Ok(done);
                };
                let more = self.token == Token::Mark(",");
                match list {
                    Pending::Array(items) => {
                        items.push(done);
                        if more {
                            self.advance()?;
                            break;
                        }
                        self.expect("]")?;
                    }
                    Pending::Dict(items, key, close) => {
                        let close = *close;
                        items.push((std::mem::take(key), done));
                        if more {
                            self.advance()?;
                            let next = self.key()?;
                            if let Some(Pending::Dict(_, key, _)) = pending.last_mut() {
                                *key = next;
                            }
                            if self.take("=")? {
                                break;
                            }
                            done = self.attr_id(Attr::Unit);
                            continue;
                        }
                        self.expect(close)?;
                    }
                }
                done = match pending.pop() {
                    Some(Pending::Array(items)) => self.attr_id(Attr::Array(items)),
                    Some(Pending::Dict(items, ..)) => self.attr_id(Attr::Dict(items)),
                    None => return Ok(done),
                };
            }
        }
    }

    /// A dictionary, a StableHLO struct, or the unqualified nested
    /// struct of a dot operand (`lhs = <scale_idx = 2>`).
    fn open_dict(&mut self) -> Result<Option<&'static str>, Malformed> {
        if self.take("{")? {
            return Ok(Some("}"));
        }
        if self.take("<")? {
            return Ok(Some(">"));
        }
        match self.token {
            // Convolutions, bounds/type_extensions, and output_operand_alias use custom parsers in `dialect_attr`.
            Token::Alias(name)
                if name.starts_with("#stablehlo.")
                    && !matches!(
                        name,
                        "#stablehlo.conv"
                            | "#stablehlo.output_operand_alias"
                            | "#stablehlo.bounds"
                            | "#stablehlo.type_extensions"
                    )
                    && !self.aliases.contains_key(name) =>
            {
                self.advance()?;
                self.expect("<").map(|()| Some(">"))
            }
            _ => Ok(None),
        }
    }

    fn key(&mut self) -> Result<String, Malformed> {
        match self.token {
            Token::Word(word) => self.advance().map(|_| word.into()),
            Token::Text(_) => self.string(),
            _ => self.error("an attribute's name"),
        }
    }

    /// The attributes between braces, by their names.
    fn dict(&mut self) -> Result<Vec<(String, AttrId)>, Malformed> {
        let before = self.module.attrs.len();
        let id = self.attr()?;
        if !matches!(self.module.attrs[id], Attr::Dict(_)) {
            return self.error("a dictionary");
        }
        if id >= before && id + 1 == self.module.attrs.len() {
            let Some(Attr::Dict(items)) = self.module.attrs.pop() else { unreachable!() };
            return Ok(items);
        }
        let Attr::Dict(items) = &self.module.attrs[id] else { unreachable!() };
        Ok(items.clone())
    }

    /// An attribute that is no list.
    fn lone(&mut self) -> Result<AttrId, Malformed> {
        let attr = match self.token {
            Token::Text(_) => {
                let text = self.string()?;
                if self.take(":")? {
                    self.plain_type()?;
                }
                Attr::String(text)
            }
            Token::Symbol(name) => {
                self.advance()?;
                self.symbol(name)?
            }
            Token::Number(number) => {
                self.advance()?;
                self.number(number)?
            }
            Token::Word("true") => self.advance().map(|_| Attr::Bool(true))?,
            Token::Word("false") => self.advance().map(|_| Attr::Bool(false))?,
            Token::Word("unit") => self.advance().map(|_| Attr::Unit)?,
            Token::Word("array") => {
                self.advance()?;
                self.array()?
            }
            Token::Word("dense") => {
                self.advance()?;
                Attr::Dense(self.dense()?)
            }
            Token::Word("loc") => self.location()?,
            Token::Word(name @ ("dense_resource" | "affine_map" | "affine_set" | "sparse" | "distinct" | "strided")) => {
                self.advance()?;
                if self.take("[")? {
                    self.skip_brackets()?;
                }
                self.expect("<")?;
                self.skip_brackets()?;
                if self.take(":")? {
                    self.plain_type()?;
                }
                Attr::Other(name.into())
            }
            Token::Alias(name) if name.starts_with('#') => {
                if let Some(Alias::Attr(attr)) = self.aliases.get(name) {
                    let attr = *attr;
                    return self.advance().map(|_| attr);
                }
                self.advance()?;
                self.dialect_attr(&name[1..])?
            }
            _ => Attr::Type(self.ty()?),
        };
        Ok(self.attr_id(attr))
    }

    fn symbol(&mut self, first: &str) -> Result<Attr, Malformed> {
        let name = |name: &str| match name.strip_prefix('"').and_then(|name| name.strip_suffix('"')) {
            Some(quoted) => unescaped(quoted),
            None => Ok(name.into()),
        };
        let mut path = vec![name(first)?];
        while self.take("::")? {
            let Token::Symbol(next) = self.token else {
                return self.error("a symbol");
            };
            path.push(name(next)?);
            self.advance()?;
        }
        Ok(Attr::Symbol(path))
    }

    /// `1 : i32`, `0.5 : f32`, or either without a type.
    fn number(&mut self, number: &str) -> Result<Attr, Malformed> {
        let is_float = number.contains('.') || !number.contains('x') && number.contains(['e', 'E']);
        let ty = if self.take(":")? {
            self.plain_type()?
        } else {
            self.element_type_id(if is_float { "f64" } else { "i64" })
        };
        let Type::Element(name) = &self.module.types[ty] else {
            return self.error("a number's type");
        };
        let bits = bits_of(number, name);
        let bits = bits.ok_or_else(|| Malformed::new(format!("{number} is no {name}")))?;
        if name.contains('f') {
            Ok(Attr::Float { ty, bits })
        } else {
            scalar_integer(name, ty, bits as i64)
        }
    }

    /// `array<T: ...>` (integers, booleans, or floats).
    fn array(&mut self) -> Result<Attr, Malformed> {
        self.expect("<")?;
        let element = self.word("an element type")?;
        let ty = self.element_type_id(element);
        if !self.take(":")? {
            self.expect(">")?;
            return Ok(Attr::DenseArray { ty, bytes: Vec::new() });
        }
        let Some(bits) = element_bits(element).filter(|bits| *bits <= 64) else {
            self.skip_brackets()?;
            return Ok(Attr::Other(format!("array<{element}>")));
        };
        let width = bits.div_ceil(8) as usize;
        let items = self.list(">", |parser| {
            let text = match parser.token {
                Token::Number(n) | Token::Word(n @ ("true" | "false")) => {
                    parser.advance()?;
                    n
                }
                _ => return parser.error("an array element"),
            };
            bits_of(text, element)
                .ok_or_else(|| Malformed::new(format!("{text} is no {element}")))
        })?;
        let mut bytes = Vec::with_capacity(items.len() * width);
        for item in items {
            bytes.extend_from_slice(&item.to_le_bytes()[..width]);
        }
        Ok(Attr::DenseArray { ty, bytes })
    }

    /// `dense<[[1, 2], [3, 4]]> : tensor<2x2xi32>`, `dense<0.0> : ...`, `dense<"0x...">: ...`.
    fn dense(&mut self) -> Result<Dense, Malformed> {
        self.expect("<")?;
        let mut items = Vec::new();
        let mut hex = None;
        let mut depth = 0usize;
        let mut nested = false;
        loop {
            match self.advance()? {
                Token::Mark("[") => (depth, nested) = (depth + 1, true),
                Token::Mark("(") => depth += 1,
                Token::Mark("]" | ")") if depth > 0 => depth -= 1,
                Token::Mark(",") if depth > 0 => {}
                Token::Mark(">") if depth == 0 => break,
                Token::Number(item) | Token::Word(item @ ("true" | "false")) => items.push(item),
                Token::Text(text) if text.starts_with("0x") => hex = Some(text),
                _ => return self.error("constant elements"),
            }
        }
        self.expect(":")?;
        let ty = self.plain_type()?;
        if let Some(hex) = hex {
            let digits = hex.as_bytes()[2..].chunks(2);
            let byte = |pair: &[u8]| std::str::from_utf8(pair).ok().and_then(|pair| u8::from_str_radix(pair, 16).ok());
            let bytes: Option<Vec<u8>> = digits.map(byte).collect();
            let bytes = bytes.ok_or_else(|| Malformed::new("constant elements are no hexadecimal number"))?;
            return self.module.dense(ty, &bytes);
        }
        let Type::Tensor { dims, element, .. } = &self.module.types[ty] else {
            return self.error("a tensor type");
        };
        let Type::Element(name) = &self.module.types[*element] else {
            return self.error("a tensor of numbers");
        };
        let count = dims.iter().try_fold(1u64, |n, dim| n.checked_mul((*dim)?));
        let (part, parts) = match name.strip_prefix("complex<").and_then(|name| name.strip_suffix('>')) {
            Some(part) => (part, 2),
            None => (name.as_str(), 1),
        };
        let splat = !nested && !items.is_empty();
        if !splat && count.and_then(|n| n.checked_mul(parts as u64)) != Some(items.len() as u64) {
            return Err(Malformed::new(format!("{} constant elements are given for {dims:?}", items.len())));
        }
        if splat && items.len() != parts {
            return Err(Malformed::new("constant elements are missing"));
        }
        let width = element_bits(part).map_or(0, |bits| bits.div_ceil(8) as usize);
        let mut bytes = Vec::with_capacity(items.len() * width);
        for item in items {
            let bits = bits_of(item, part).ok_or_else(|| Malformed::new(format!("{item} is no {part}")))?;
            bytes.extend_from_slice(&bits.to_le_bytes()[..width]);
        }
        Ok(Dense { ty, bytes, splat })
    }

    /// `loc(...)`, as [`Attr::Location`] has it: a quoted text followed by a line is a file's, and the first other one in
    /// it is the name of the place, as a call's callee comes before its caller; else the alias of another.
    fn location(&mut self) -> Result<Attr, Malformed> {
        self.advance()?;
        self.expect("(")?;
        let (mut name, mut source, mut alias) = (None, None, None);
        let mut depth = 1usize;
        loop {
            match self.token {
                Token::Mark("<" | "(" | "[" | "{") => depth += 1,
                Token::Mark(">" | ")" | "]" | "}") => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                Token::Text(text) => {
                    self.advance()?;
                    if !self.take(":")? {
                        if name.is_none() {
                            name = Some(self.attr_id(Attr::String(unescaped(text)?)));
                        }
                    } else if let (None, Token::Number(line)) = (source, self.token) {
                        let line = line.parse().map_err(|_| Malformed::new(format!("line {line} is no number")))?;
                        source = Some((self.attr_id(Attr::String(unescaped(text)?)), line));
                    }
                    continue;
                }
                Token::Alias(text) if alias.is_none() => alias = Some(text.to_owned()),
                Token::End => return self.error("a closing bracket"),
                _ => {}
            }
            self.advance()?;
        }
        self.advance()?;
        Ok(Attr::Location { name, source, of: Vec::new(), alias })
    }

    /// An attribute of a dialect: what is after the `#`, whose name has been passed.
    fn dialect_attr(&mut self, name: &str) -> Result<Attr, Malformed> {
        if name.starts_with("sdy") {
            let short = name == "sdy";
            let kind = if short {
                self.expect("<")?;
                self.word("an attribute of the sdy dialect")?
            } else {
                name.trim_start_matches("sdy.")
            };
            let found = self.sdy_attr(kind, short)?;
            return Ok(found.unwrap_or_else(|| Attr::Other(format!("sdy.{kind}"))));
        }
        if !self.take("<")? {
            return Ok(Attr::Other(name.into()));
        }
        // `#stablehlo.bounds<16, ?>`
        if name == "stablehlo.bounds" {
            let bounds = self.list(">", |parser| {
                if parser.take("?")? {
                    Ok(None)
                } else {
                    let n = parser.integer()?;
                    u64::try_from(n)
                        .map(Some)
                        .map_err(|_| Malformed::new(format!("negative dimension bound {n}")))
                }
            })?;
            return Ok(Attr::Bounds(bounds));
        }
        // `#stablehlo.type_extensions<bounds = [16, ?]>` / `#vhlo.type_extensions_v1<bounds = [16, -9223372036854775808]>`
        if matches!(name, "stablehlo.type_extensions" | "vhlo.type_extensions_v1") {
            let key = self.word("`bounds`")?;
            if key != "bounds" {
                return Err(Malformed::new(format!("unknown type_extensions field {key}")));
            }
            self.expect("=")?;
            self.expect("[")?;
            let bounds = self.list("]", |parser| {
                if parser.take("?")? {
                    Ok(None)
                } else {
                    Ok(u64::try_from(parser.integer()?).ok())
                }
            })?;
            self.expect(">")?;
            return Ok(Attr::Bounds(bounds));
        }
        // `#stablehlo.channel_handle<handle = 1, type = 2>`, as a dictionary of the two.
        if name == "stablehlo.channel_handle" {
            let fields = self.list(">", |parser| {
                let field = parser.word("a field of a channel handle")?.to_owned();
                parser.expect("=")?;
                let ty = parser.element_type_id("i64");
                let value = parser.integer()?;
                Ok((field, parser.attr_id(Attr::Integer { ty, value })))
            })?;
            return Ok(Attr::Dict(fields));
        }
        // `#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>`
        if name == "stablehlo.output_operand_alias" {
            let mut output_tuple_indices = Vec::new();
            let mut operand_index = 0i64;
            let mut operand_tuple_indices = Vec::new();
            self.list(">", |parser| {
                let key = parser.word("a field of output_operand_alias")?;
                parser.expect("=")?;
                match key {
                    "output_tuple_indices" => {
                        parser.expect("[")?;
                        output_tuple_indices = parser.list("]", Self::integer)?;
                    }
                    "operand_index" => {
                        operand_index = parser.integer()?;
                    }
                    "operand_tuple_indices" => {
                        parser.expect("[")?;
                        operand_tuple_indices = parser.list("]", Self::integer)?;
                    }
                    other => return Err(Malformed::new(format!("unknown output_operand_alias field {other}"))),
                }
                Ok(())
            })?;
            return Ok(Attr::OutputOperandAlias { output_tuple_indices, operand_index, operand_tuple_indices });
        }
        // `#stablehlo<precision DEFAULT>`.
        if name == "stablehlo" {
            let kind = self.word("an attribute of the stablehlo dialect")?;
            if let Token::Word(case) = self.token {
                self.advance()?;
                self.expect(">")?;
                return Ok(Attr::Case(case.into()));
            }
            self.skip_brackets()?;
            return Ok(Attr::Other(format!("stablehlo.{kind}")));
        }
        self.skip_brackets()?;
        Ok(Attr::Other(name.into()))
    }

    // --- sharding -------------------------------------------------------------------------------

    /// The Shardy attribute `kind`; `short` where its brackets are open already.
    fn sdy_attr(&mut self, kind: &str, short: bool) -> Result<Option<Attr>, Malformed> {
        if !short && !self.take("<")? {
            return Ok(None);
        }
        let attr = match kind {
            "mesh" => self.mesh()?,
            "sharding" => self.sharding()?,
            "sharding_per_value" => {
                self.expect("[")?;
                let shardings = self.list("]", |parser| {
                    parser.expect("<")?;
                    let sharding = parser.sharding()?;
                    parser.expect(">")?;
                    Ok(parser.attr_id(sharding))
                })?;
                Attr::Array(shardings)
            }
            "manual_axes" => {
                self.expect("{")?;
                Attr::Array(self.axes()?)
            }
            "propagation_direction" => Attr::Case(self.word("a propagation direction")?.into()),
            _ => {
                self.skip_brackets()?;
                return Ok(None);
            }
        };
        self.expect(">")?;
        Ok(Some(attr))
    }

    /// `["data"=4, "model"=2], device_ids=[...]`.
    fn mesh(&mut self) -> Result<Attr, Malformed> {
        self.expect("[")?;
        let axes = self.list("]", |parser| {
            let name = parser.string()?;
            parser.expect("=")?;
            let size = parser.integer()?;
            Ok(parser.attr_id(Attr::MeshAxis { name, size }))
        })?;
        let mut device_ids = Vec::new();
        if self.take(",")? {
            if !self.take_word("device_ids")? {
                return self.error("`device_ids`");
            }
            self.expect("=")?;
            self.expect("[")?;
            device_ids = self.list("]", Self::integer)?;
        }
        Ok(Attr::Mesh { axes, device_ids })
    }

    /// `@mesh, [{"data"}, {}], replicated={...}, unreduced={...}`.
    fn sharding(&mut self) -> Result<Attr, Malformed> {
        let mesh = if self.take_word("mesh")? {
            self.expect("<")?;
            let mesh = self.mesh()?;
            self.expect(">")?;
            mesh
        } else if let Token::Symbol(name) = self.token {
            self.advance()?;
            self.symbol(name)?
        } else {
            return self.error("a mesh");
        };
        let mesh = self.attr_id(mesh);
        self.expect(",")?;
        self.expect("[")?;
        let dims = self.list("]", Self::dimension)?;
        let (mut replicated, mut unreduced) = (Vec::new(), Vec::new());
        while self.take(",")? {
            let axes = match self.word("`replicated` or `unreduced`")? {
                "replicated" => &mut replicated,
                "unreduced" => &mut unreduced,
                _ => return self.error("the axes of `replicated` or `unreduced`"),
            };
            self.expect("=")?;
            self.expect("{")?;
            *axes = self.axes()?;
        }
        Ok(Attr::Sharding { mesh, dims, replicated, unreduced })
    }

    /// `{"a", "b":(1)2, ?}p1`: the axes a dimension is split over, whether it may be split further, and how
    /// early to decide that.
    fn dimension(&mut self) -> Result<AttrId, Malformed> {
        self.expect("{")?;
        let (mut axes, mut closed) = (Vec::new(), true);
        while !self.take("}")? {
            if self.take("?")? {
                closed = false;
            } else {
                axes.push(self.axis()?);
            }
            if self.token != Token::Mark("}") {
                self.expect(",")?;
            }
        }
        let mut priority = None;
        if let Token::Word(word) = self.token
            && let Some(level) = word.strip_prefix('p').and_then(|level| level.parse().ok())
        {
            self.advance()?;
            priority = Some(level);
        }
        Ok(self.attr_id(Attr::Dimension { axes, closed, priority }))
    }

    /// Axes up to the closing brace.
    fn axes(&mut self) -> Result<Vec<AttrId>, Malformed> {
        self.list("}", Self::axis)
    }

    /// `"a"`, or the part `"a":(2)4` of it.
    fn axis(&mut self) -> Result<AttrId, Malformed> {
        let name = self.string()?;
        let sub = if self.take(":")? { Some(self.sub_axis()?) } else { None };
        Ok(self.attr_id(Attr::Axis { name, sub }))
    }

    fn sub_axis(&mut self) -> Result<AttrId, Malformed> {
        self.expect("(")?;
        let pre_size = self.integer()?;
        self.expect(")")?;
        let size = self.integer()?;
        Ok(self.attr_id(Attr::SubAxis { pre_size, size }))
    }

    // --- operations -----------------------------------------------------------------------------

    fn module(mut self) -> Result<(), Malformed> {
        self.module.blocks.push(Block::default());
        let mut open: Vec<Open<'t>> = Vec::new();
        let mut names = Names::default();
        let mut block: BlockId = 0;
        loop {
            if self.token == Token::End && open.is_empty() {
                break;
            }
            if let Some(around) = open.last()
                && self.token == Token::Mark("}")
            {
                names.forget(around.defined);
                self.advance()?;
                if self.take(",")? {
                    self.expect("{")?;
                    block = self.region(around.op, &mut names)?;
                    continue;
                }
                self.expect(")")?;
                block = around.block;
                self.op_end(around.op, around.results, &around.operands, &mut names)?;
                open.pop();
                continue;
            }
            if let Token::Alias(name) = self.token {
                self.alias(name)?;
                continue;
            }
            if let (Token::Block(_), Some(around)) = (self.token, open.last()) {
                block = self.new_block(around.op);
                self.block_args(block, &mut names)?;
                continue;
            }
            let mut results = None;
            if let Token::Value(value) = self.token {
                self.advance()?;
                results = Some(match value.split_once(':') {
                    Some((name, count)) => {
                        (name, count.parse().map_err(|_| Malformed::new(format!("%{value} is no list of results")))?)
                    }
                    None => (value, 1),
                });
                self.expect("=")?;
            }
            if !matches!(self.token, Token::Text(_)) {
                return self.error("an operation in the generic form, its name in quotes,");
            }
            let name = self.string()?;
            self.expect("(")?;
            let operands = self.list(")", Self::used)?;
            if self.token == Token::Mark("[") {
                return self.error("an operation that does not branch");
            }
            let mut attrs = Vec::new();
            if self.take("<")? {
                attrs = self.dict()?;
                self.expect(">")?;
            }
            let op = Op { name, attrs, operands: Vec::new(), results: Vec::new(), regions: Vec::new(), location: None };
            self.module.ops.push(op);
            let op = self.module.ops.len() - 1;
            self.module.blocks[block].ops.push(op);
            if self.take("(")? {
                self.expect("{")?;
                open.push(Open { op, results, operands, block, defined: names.defined.len() });
                block = self.region(op, &mut names)?;
            } else {
                self.op_end(op, results, &operands, &mut names)?;
            }
        }
        self.module.top = std::mem::take(&mut self.module.blocks[0].ops);
        // MLIR writes the aliases of locations after what uses them.
        for at in 0..self.module.attrs.len() {
            let Attr::Location { alias: Some(alias), .. } = &self.module.attrs[at] else { continue };
            if let Some(Alias::Attr(aliased)) = self.aliases.get(alias.as_str()).copied()
                && let Attr::Location { of, .. } = &mut self.module.attrs[at]
            {
                of.push(aliased);
            }
        }
        Ok(())
    }

    /// Starts a region of `op`; its first block, which has a label only if it has arguments.
    fn region(&mut self, op: OpId, names: &mut Names<'t>) -> Result<BlockId, Malformed> {
        self.module.ops[op].regions.push(Vec::new());
        if self.token == Token::Mark("}") {
            return Ok(0);
        }
        let block = self.new_block(op);
        if let Token::Block(_) = self.token {
            self.block_args(block, names)?;
        }
        Ok(block)
    }

    fn new_block(&mut self, op: OpId) -> BlockId {
        self.module.blocks.push(Block::default());
        let block = self.module.blocks.len() - 1;
        if let Some(region) = self.module.ops[op].regions.last_mut() {
            region.push(block);
        }
        block
    }

    /// `^bb0(%arg0: tensor<f32>):`.
    fn block_args(&mut self, block: BlockId, names: &mut Names<'t>) -> Result<(), Malformed> {
        self.advance()?;
        if self.take("(")? {
            let args = self.list(")", |parser| {
                let (name, _) = parser.used()?;
                parser.expect(":")?;
                let ty = parser.plain_type()?;
                if parser.token == Token::Word("loc") {
                    parser.location()?;
                }
                Ok((name, ty))
            })?;
            for (name, ty) in args {
                let value = self.define((name, 0), ty, names);
                self.module.blocks[block].args.push(value);
            }
        }
        self.expect(":")
    }

    fn define(&mut self, name: Used<'t>, ty: TypeId, names: &mut Names<'t>) -> ValueId {
        self.module.values.push(ty);
        names.define(name, self.module.values.len() - 1);
        self.module.values.len() - 1
    }

    /// `%0`, or `%0#1` for the second result of that name.
    fn used(&mut self) -> Result<Used<'t>, Malformed> {
        let Token::Value(value) = self.token else {
            return self.error("a value");
        };
        self.advance()?;
        match value.split_once('#') {
            Some((name, nth)) => {
                Ok((name, nth.parse().map_err(|_| Malformed::new(format!("%{value} is no result")))?))
            }
            None => Ok((value, 0)),
        }
    }

    /// The part of an operation after its regions: ` {attrs} : (operand types) -> result types loc(...)`.
    fn op_end(
        &mut self,
        op: OpId,
        results: Option<(&'t str, usize)>,
        operands: &[Used<'t>],
        names: &mut Names<'t>,
    ) -> Result<(), Malformed> {
        if self.token == Token::Mark("{") {
            let attrs = self.dict()?;
            self.module.ops[op].attrs.extend(attrs);
        }
        self.expect(":")?;
        self.expect("(")?;
        let inputs = self.list(")", Self::plain_type)?;
        self.expect("->")?;
        let types = self.types()?;
        if self.token == Token::Word("loc") {
            let location = self.location()?;
            self.module.ops[op].location = Some(self.attr_id(location));
        }
        let (name, count) = results.unwrap_or(("", 0));
        if inputs.len() != operands.len() || types.len() != count && results.is_some() {
            let op = &self.module.ops[op].name;
            return Err(Malformed::new(format!("{op} does not have as many operands or results as types")));
        }
        for (used, ty) in operands.iter().zip(inputs) {
            let value = names.values.get(used).copied();
            let value = value.ok_or_else(|| Malformed::new(format!("%{} is not defined before its use", used.0)))?;
            if self.module.values[value] != ty {
                return Err(Malformed::new(format!("%{} is used as another type than its own", used.0)));
            }
            self.module.ops[op].operands.push(value);
        }
        for (nth, ty) in types.into_iter().enumerate() {
            let value = self.define((name, nth), ty, names);
            self.module.ops[op].results.push(value);
        }
        // The fields of a struct are attributes of their own in StableHLO's portable form.
        if self.module.ops[op]
            .attrs
            .iter()
            .any(|(name, _)| name == "channel_handle" || name.ends_with("dimension_numbers"))
        {
            let attrs = std::mem::take(&mut self.module.ops[op].attrs);
            let mut flat = Vec::with_capacity(attrs.len());
            for (name, attr) in attrs {
                match &self.module.attrs[attr] {
                    Attr::Dict(fields) if name == "channel_handle" => {
                        let handle = fields.iter().find(|(field, _)| field == "handle");
                        flat.extend(handle.map(|(_, handle)| ("channel_id".into(), *handle)));
                        let kind = fields.iter().find(|(field, _)| field == "type");
                        flat.extend(kind.map(|(_, kind)| ("channel_type".into(), *kind)));
                    }
                    Attr::Dict(fields) if name.ends_with("dimension_numbers") => flat.extend(fields.iter().cloned()),
                    _ => flat.push((name, attr)),
                }
            }
            self.module.ops[op].attrs = flat;
        }
        Ok(())
    }

    /// `#name = attribute` or `!name = type`.
    fn alias(&mut self, name: &'t str) -> Result<(), Malformed> {
        self.advance()?;
        self.expect("=")?;
        let alias = if name.starts_with('!') { Alias::Type(self.ty()?) } else { Alias::Attr(self.attr()?) };
        self.aliases.insert(name, alias);
        Ok(())
    }
}

/// The quoted string `text` starts with, quotes and all.
fn quoted(text: &str) -> Option<&str> {
    let mut escaped = false;
    for (at, byte) in text.bytes().enumerate().skip(1) {
        match byte {
            _ if escaped => escaped = false,
            b'\\' => escaped = true,
            b'"' => return Some(&text[..=at]),
            b'\n' => return None,
            _ => {}
        }
    }
    None
}

/// The length of the number `text` starts with.
fn number(text: &str) -> usize {
    if let Some(digits) = text.strip_prefix("0x") {
        return 2 + run_len(digits, |b| b.is_ascii_hexdigit());
    }
    let digits = |from: usize| run_len(&text[from..], |b| b.is_ascii_digit());
    let mut len = digits(0);
    if !text[len..].starts_with('.') {
        return len;
    }
    len += 1 + digits(len + 1);
    if text[len..].starts_with(['e', 'E']) {
        let sign = usize::from(text[len + 1..].starts_with(['+', '-']));
        let exponent = digits(len + 1 + sign);
        if exponent > 0 {
            len += 1 + sign + exponent;
        }
    }
    len
}

fn unescaped(text: &str) -> Result<String, Malformed> {
    if !text.as_bytes().contains(&b'\\') {
        return Ok(text.to_owned());
    }
    let mut bytes = Vec::with_capacity(text.len());
    let mut rest = text.as_bytes();
    while let Some((first, more)) = rest.split_first() {
        rest = more;
        if *first != b'\\' {
            bytes.push(*first);
            continue;
        }
        let hex = |pair: &[u8]| std::str::from_utf8(pair).ok().and_then(|pair| u8::from_str_radix(pair, 16).ok());
        let (byte, len) = match rest {
            [byte @ (b'\\' | b'"'), ..] => (*byte, 1),
            [b'n', ..] => (b'\n', 1),
            [b't', ..] => (b'\t', 1),
            [high, low, ..] if hex(&[*high, *low]).is_some() => (hex(&[*high, *low]).unwrap_or(0), 2),
            _ => return Err(Malformed::new(format!("\"{text}\" has an unknown escape"))),
        };
        bytes.push(byte);
        rest = &rest[len..];
    }
    String::from_utf8(bytes).map_err(|_| Malformed::new(format!("\"{text}\" is not UTF-8")))
}

fn parse_integer(number: &str) -> Option<i64> {
    match number.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok().map(|val| val as i64),
        None => number.parse().ok().or_else(|| number.parse::<u64>().ok().map(|val| val as i64)),
    }
}

/// The bits of `number` as a value of element type `name`.
fn bits_of(number: &str, name: &str) -> Option<u64> {
    match number {
        "true" | "false" => return (name == "i1").then(|| (number == "true").into()),
        _ => {}
    }
    let bits = element_bits(name).filter(|bits| *bits <= 64)?;
    if !name.contains('f') {
        let val = parse_integer(number)?;
        let unused = 64 - bits;
        let fits = val << unused >> unused == val || (val as u64) << unused >> unused == val as u64;
        return fits.then_some((val as u64) << unused >> unused);
    }
    // A hexadecimal number gives a float's bits.
    if number.starts_with("0x") {
        return parse_integer(number).map(|val| val as u64).filter(|val| bits == 64 || val >> bits == 0);
    }
    crate::number::from_decimal(number, name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attr(text: &str) -> Result<(Attr, Module), Malformed> {
        let mut module = Module::default();
        let attr = Parser::new(text, &mut module)?.lone_attr()?;
        Ok((attr, module))
    }

    #[test]
    fn nothing_nested_takes_stack() {
        let deep = 1_000_000;
        assert!(attr(&"tensor<".repeat(deep)).is_err());
        for (open, close) in [("[", "]"), ("{a = ", "}"), ("#stablehlo.dot<a = ", ">"), ("[{a = #stablehlo.dot<a = ", ">}]")] {
            let text = format!("{}1{}", open.repeat(deep), close.repeat(deep));
            assert!(attr(&text).is_ok());
            assert!(attr(&open.repeat(deep)).is_err());
        }
        let regions = format!("{}{}", "\"a\"() ({".repeat(deep), "}) : () -> ()".repeat(deep));
        assert_eq!(read(&regions).map(|module| module.ops.len()), Ok(deep));
    }

    #[test]
    fn constants_keep_their_values() {
        let dense = |text: &str| match attr(text) {
            Ok((Attr::Dense(Dense { bytes, splat, .. }), _)) => (bytes, splat),
            other => panic!("{text}: {other:?}"),
        };
        assert_eq!(dense("dense<[1, -2]> : tensor<2xi8>"), (vec![1, 0xfe], false));
        assert_eq!(dense("dense<true> : tensor<7xi1>"), (vec![1], true));
        assert_eq!(dense("dense<[[1.5], [2.0]]> : tensor<2x1xf16>"), (vec![0, 0x3e, 0, 0x40], false));
        assert_eq!(dense("dense<0xFF800000> : tensor<f32>"), (vec![0, 0, 0x80, 0xff], true));
        assert_eq!(dense("dense<\"0x0100000002000000\"> : tensor<2xi32>"), (vec![1, 0, 0, 0, 2, 0, 0, 0], false));
        assert_eq!(dense("dense<> : tensor<0xi32>"), (vec![], false));
        for bad in ["dense<[1, 2]> : tensor<3xi32>", "dense<300> : tensor<i8>", "dense<1> : i32", "dense<[1> : tensor<i32>"] {
            assert!(attr(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn values_are_known_only_where_they_are_defined() {
        let scoped = "\"a\"() ({ %0 = \"b\"() : () -> i32 }, { \"c\"(%0) : (i32) -> () }) : () -> ()";
        assert!(read(scoped).is_err());
        let after = "\"a\"() ({ %0 = \"b\"() : () -> i32 }) : () -> () \"c\"(%0) : (i32) -> ()";
        assert!(read(after).is_err());
        let around = "%0 = \"b\"() : () -> i32 \"a\"() ({ \"c\"(%0) : (i32) -> () }) : () -> ()";
        assert!(read(around).is_ok());
        assert!(read("%0:2 = \"b\"() : () -> i32").is_err());
        assert!(read("stablehlo.add %0, %1 : tensor<f32>").is_err());
    }

    #[test]
    fn cached_tensors_and_dicts_match_uncached_parsing() {
        // Consecutive aliased `<#d>` dicts immediately after `#d` (must not pop `#d`), inline `{}`
        // dict pop, repeated simple tensors, encoded/complex bypass, and `ty()` nested `tuple<...>`.
        let src = r#"
          #d = {k = "a\nb", plain = "ok"}
          %0 = "op.a"() <#d> : () -> tensor<2x?xf32>
          %1 = "op.b"(%0) <#d> : (tensor<2x?xf32>) -> tensor<2x?xf32>
          %2 = "op.c"(%1) {x = 1 : i64, t = tuple<tensor<2x?xf32>, tensor<2x?xf32>>} : (tensor<2x?xf32>) -> tensor<2x?xf32, #sdy.sharding<@m, [{}, {}]>>
          %3 = "op.d"(%2) : (tensor<2x?xf32, #sdy.sharding<@m, [{}, {}]>>) -> tensor<complex<f32>>
        "#;
        let m = read(src).expect("module parses");
        assert_eq!(m.ops.len(), 4);
        // Both consecutive <#d> ops keep exact escaped/unescaped entries without dangling #d.
        for op_i in [0usize, 1] {
            let k_attr = m.ops[op_i].attrs.iter().find(|(k, _)| k == "k").expect("k attr").1;
            let p_attr = m.ops[op_i].attrs.iter().find(|(k, _)| k == "plain").expect("plain attr").1;
            assert_eq!(m.attrs[k_attr], Attr::String("a\nb".into()));
            assert_eq!(m.attrs[p_attr], Attr::String("ok".into()));
        }
        // Repeated simple tensor<2x?xf32> shares the exact interned TypeId, including inside tuple<...>.
        let t_a = m.values[m.ops[0].results[0]];
        let t_b = m.values[m.ops[1].results[0]];
        assert_eq!(t_a, t_b);
        let t_attr = m.ops[2].attrs.iter().find(|(k, _)| k == "t").expect("t attr").1;
        let Attr::Type(tuple_ty) = m.attrs[t_attr] else { panic!("expected type attr") };
        let Type::Tuple(items) = &m.types[tuple_ty] else { panic!("expected tuple type") };
        assert_eq!(items.as_slice(), &[t_a, t_a]);
        // Standalone lone_type exercises nested `>>` right after a cached tensor.
        let mut lone_mod = Module::default();
        let lone_tuple = Parser::new("tuple<tensor<2x?xf32>, tensor<2x?xf32>>", &mut lone_mod)
            .and_then(Parser::lone_type)
            .expect("lone tuple parses");
        assert!(matches!(lone_tuple, Type::Tuple(ref elems) if elems.len() == 2 && elems[0] == elems[1]));
        // Encoded tensor must stay distinct from unencoded tensor<2x?xf32>.
        let t_c = m.values[m.ops[2].results[0]];
        assert_ne!(t_a, t_c);
        assert!(matches!(m.types[t_c], Type::Tensor { encoded: true, .. }));
        // Invalid simple-looking tensor must never poison cache.
        assert!(read("%0 = \"a\"() : () -> tensor<tensor>").is_err());
    }
}
