//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub mod opt;
mod pairs;

/// Fast, deterministic non-cryptographic hasher (FxHash) for internal lookup
/// tables that are never iterated (so output ordering never depends on hashes).
#[derive(Default)]
pub(super) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    pub(super) fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.add(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().expect("2 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
}

pub(super) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    /// A native 16-bit float (`half` with the module's low-precision
    /// types native, SM 6.2): only with `emit::f16_host`.
    Half,
    Float,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    /// Float to half ([`TypeDef::Half`]).
    FpTrunc = 7,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    // FALSE and TRUE are not emitted: WARP removes its device on them (and
    // DXC folds them away), so constant compares lower as constants.
    #[allow(dead_code)]
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    #[allow(dead_code)]
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: FxHashMap<TypeDef, u32>,
    /// Cached primitive type ids, populated on first insertion so `types` order
    /// is unchanged while hot queries (`i32`, `bool`, `void`, `f32`) avoid hashing.
    ty_void: Option<Ty>,
    ty_i1: Option<Ty>,
    ty_i8: Option<Ty>,
    ty_i32: Option<Ty>,
    ty_f32: Option<Ty>,
    consts: Vec<(Ty, Const)>,
    const_ids: FxHashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: FxHashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// Whether the module's 16-bit types are native ones (set by the
    /// shader that declares them, `shader::Shader::finish`).
    pub native16: bool,
}

impl Module {
    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = Ty(self.types.len() as u32);
        match def {
            TypeDef::Void => self.ty_void = Some(t),
            TypeDef::Int(1) => self.ty_i1 = Some(t),
            TypeDef::Int(8) => self.ty_i8 = Some(t),
            TypeDef::Int(32) => self.ty_i32 = Some(t),
            TypeDef::Float => self.ty_f32 = Some(t),
            _ => {}
        }
        self.types.push(def.clone());
        self.type_ids.insert(def, t.0);
        t
    }

    pub fn void(&mut self) -> Ty {
        if let Some(t) = self.ty_void {
            return t;
        }
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        match bits {
            1 => {
                if let Some(t) = self.ty_i1 {
                    return t;
                }
            }
            8 => {
                if let Some(t) = self.ty_i8 {
                    return t;
                }
            }
            32 => {
                if let Some(t) = self.ty_i32 {
                    return t;
                }
            }
            _ => {}
        }
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        if let Some(t) = self.ty_f32 {
            return t;
        }
        self.ty(TypeDef::Float)
    }
    /// The native 16-bit float type. A module that uses it is written with
    /// the data layout of native low-precision types ([`Self::native16`]),
    /// and its shader must declare them (`shader::flags::NATIVE_LOW_PRECISION`).
    pub fn half(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        let key = (ty, c);
        if let Some(&i) = self.const_ids.get(&key) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push(key.clone());
        self.const_ids.insert(key, i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The bits of the integer type `ty`; `None` for any other type.
    fn int_width(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(b) => Some(b),
            _ => None,
        }
    }

    /// The value of a float constant as the lowering makes one (a float
    /// constant, or the bits of an i32 constant read as a float, either
    /// with the absolute value or the negation the lowering makes of a
    /// source); `None` for anything else. For `LARP_RDNA_FLOAT`
    /// (`emit::rdna_float`).
    pub fn float_value(&self, v: V) -> Option<f32> {
        self.float_value_within(v, 4)
    }

    fn float_value_within(&self, v: V, depth: u32) -> Option<f32> {
        let is_f32 = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Float;
        match v {
            V::Const(i) => match self.consts[i as usize] {
                (ty, Const::Float(bits)) if is_f32(ty) => Some(f32::from_bits(bits)),
                _ => None,
            },
            V::Inst(i) if depth > 0 => {
                let inst = &self.insts[i as usize];
                if !is_f32(inst.ty) {
                    return None;
                }
                match &inst.op {
                    Op::Cast(Cast::Bitcast, x) => {
                        let n = self.int_value(*x)?;
                        (self.int_width(self.type_of(*x)) == Some(32)).then(|| f32::from_bits(n as u32))
                    }
                    // `fsub -0.0, x`: a source's negation.
                    Op::Bin(Bin::Sub, z, x)
                        if self.float_value_within(*z, 0).map(f32::to_bits) == Some(0x8000_0000) =>
                    {
                        self.float_value_within(*x, depth - 1).map(|x| -x)
                    }
                    // FAbs: a source's absolute value.
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.unary.f32"
                            && args.first().and_then(|&o| self.int_value(o)) == Some(6) =>
                    {
                        self.float_value_within(*args.get(1)?, depth - 1).map(f32::abs)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// An upper bound of the unsigned 32-bit integer `v` that holds for
    /// every input, from what it is made of (constants, masks, shifts,
    /// sums that cannot pass 2^32, selects, unsigned minima); 2^32 - 1
    /// where nothing smaller is known. For `LARP_ADDR_FOLD`
    /// (`emit::addr_fold`).
    pub fn upper_bound(&self, v: V) -> u64 {
        self.upper_bound_within(v, 8)
    }

    fn upper_bound_within(&self, v: V, depth: u32) -> u64 {
        const ANY: u64 = u32::MAX as u64;
        match v {
            V::Const(i) => match self.consts[i as usize] {
                (ty, Const::Int(x)) => match self.int_width(ty) {
                    Some(b @ 1..=32) => (x as u64) & ((1u64 << b) - 1),
                    _ => ANY,
                },
                _ => ANY,
            },
            V::Inst(i) if depth > 0 => {
                let inst = &self.insts[i as usize];
                if self.int_width(inst.ty) != Some(32) {
                    return ANY;
                }
                let ub = |x: V| self.upper_bound_within(x, depth - 1);
                let k = |x: V| self.int_value(x).map(|n| n as u64 & ANY);
                match &inst.op {
                    Op::Bin(Bin::And, a, b) => ub(*a).min(ub(*b)),
                    Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                        // Every bit up to the highest either may have.
                        let m = ub(*a).max(ub(*b));
                        if m == 0 { 0 } else { ((1u64 << (64 - m.leading_zeros())) - 1).min(ANY) }
                    }
                    Op::Bin(Bin::Add, a, b) => (ub(*a) + ub(*b)).min(ANY),
                    Op::Bin(Bin::LShr, a, s) => match k(*s) {
                        Some(s) if s < 32 => ub(*a) >> s,
                        _ => ANY,
                    },
                    Op::Bin(Bin::Shl, a, s) => match k(*s) {
                        Some(s) if s < 32 => (ub(*a) << s).min(ANY),
                        _ => ANY,
                    },
                    // (A quotient by 0 is 2^32 - 1 in DXIL.)
                    Op::Bin(Bin::UDiv, a, d) => match k(*d) {
                        Some(d) if d > 0 => ub(*a) / d,
                        _ => ANY,
                    },
                    Op::Bin(Bin::URem, a, d) => match k(*d) {
                        Some(d) if d > 0 => ub(*a).min(d - 1),
                        _ => ANY,
                    },
                    Op::Select(_, a, b) => ub(*a).max(ub(*b)),
                    Op::Cast(Cast::ZExt, x) => match self.int_width(self.type_of(*x)) {
                        Some(b) if b < 32 => (1u64 << b) - 1,
                        _ => ANY,
                    },
                    // UMin and UMax (`dx.op.binary.i32`, opcodes 40 and 39).
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.binary.i32" && args.len() == 3 =>
                    {
                        match self.int_value(args[0]) {
                            Some(40) => ub(args[1]).min(ub(args[2])),
                            Some(39) => ub(args[1]).max(ub(args[2])),
                            _ => ANY,
                        }
                    }
                    _ => ANY,
                }
            }
            _ => ANY,
        }
    }

    #[cfg(all(test, windows))]
    pub(super) fn typed_buffer_accesses(&self) -> impl Iterator<Item = (&str, [i64; 2], Option<i64>)> {
        self.insts.iter().filter_map(move |inst| {
            let Op::Call(func, args) = &inst.op else { return None };
            let name = self.funcs[*func as usize].name.as_str();
            let store = name.starts_with("dx.op.bufferStore.");
            if !store && !name.starts_with("dx.op.bufferLoad.") {
                return None;
            }
            let V::Inst(handle) = *args.get(1)? else { return None };
            let Op::Call(annotate, props) = &self.insts[handle as usize].op else { return None };
            if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *props.get(2)? else { return None };
            let Const::Aggregate(values) = &self.consts[props as usize].1 else { return None };
            let [kind, format] = values.as_slice() else { return None };
            let props = [self.int_value(V::Const(*kind))?, self.int_value(V::Const(*format))?];
            let mask = if store { self.int_value(*args.last()?) } else { None };
            Some((name, props, mask))
        })
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// Looks up an already-declared `dx.op.<name>` function without allocating
    /// a `String` or parameter `Vec<Ty>` on hit, verifying its stored signature
    /// matches `(ret, [opcode_ty, args...])` so no type-table side effect is
    /// ever bypassed on a mismatch.
    pub(crate) fn existing_dx_op(
        &self,
        name: &str,
        ret: Ty,
        opcode_ty: Ty,
        args: &[V],
    ) -> Option<V> {
        let mut buf = [0u8; 64];
        let id = if 6 + name.len() <= buf.len() {
            buf[..6].copy_from_slice(b"dx.op.");
            buf[6..6 + name.len()].copy_from_slice(name.as_bytes());
            let key = std::str::from_utf8(&buf[..6 + name.len()]).ok()?;
            *self.func_ids.get(key)?
        } else {
            let full = format!("dx.op.{name}");
            *self.func_ids.get(&full)?
        };
        let fty = self.funcs[id as usize].ty;
        let TypeDef::Func(f_ret, ref f_params) = self.types[fty.0 as usize] else {
            return None;
        };
        if f_ret != ret || f_params.len() != 1 + args.len() || f_params[0] != opcode_ty {
            return None;
        }
        for (&p, &a) in f_params[1..].iter().zip(args) {
            if p != self.type_of(a) {
                return None;
            }
        }
        Some(V::Func(id))
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// How `block` ends, once it does.
    pub fn term(&self, block: usize) -> Option<Term> {
        self.blocks[block].term
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// Gives every loop one latch ([`Self::split_shared_latches`],
    /// [`Self::unify_latches`]) and changes nothing else: no value is
    /// rerouted or left undefined. dxil-spirv's structurizer (vkd3d-proton
    /// v3.1-83 and later) converts programs with several returns and loops
    /// of several exits as they are, but never finishes on a header with two
    /// back edges. Its legacy structurizer, in older vkd3d-proton builds, got
    /// loops leaving both to a return and to the code after them wrong, and
    /// the NVIDIA Linux driver crashed compiling what it made of them; the
    /// module is not reshaped for those builds.
    pub fn single_latches(&mut self) {
        let analysis = self.analyze();
        let split = self.split_shared_latches(&analysis.0, &analysis.2);
        if split {
            let analysis = self.analyze();
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        } else {
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        }
    }

    /// Defers `dx.op.discard` calls in reachable `Term::Ret` blocks into a
    /// single unified exit block with a `phi i1` condition when a pixel shader
    /// has two or more reachable returns. Avoids an AMD RDNA 2 `amdxc64.dll`
    /// (`SC`) miscompilation where `discard; ret` in an early exit before WQM
    /// sampling revives dead quads via `s_wqm -> s_and exec -> s_andn2 exec`.
    ///
    /// Returns the number of `dx.op.discard` calls stripped from individual
    /// return blocks, or `0` if the CFG was left unchanged (e.g. fewer than
    /// two deferrable returns or no `Ret` block contained an active discard).
    pub fn unify_pixel_discards(&mut self) -> usize {
        let Some(&discard_fn) = self.func_ids.get("dx.op.discard") else {
            return 0;
        };
        let (rpo, _, _) = self.analyze();
        let rets: Vec<usize> = rpo
            .into_iter()
            .filter(|&b| matches!(self.blocks[b].term, Some(Term::Ret)))
            .collect();
        if rets.len() < 2 {
            return 0;
        }
        struct Deferred {
            block: usize,
            always_true: bool,
            conds: Vec<V>,
            discards: usize,
        }
        let mut plan = Vec::with_capacity(rets.len());
        let mut stripped = 0usize;
        let mut active_stripped = 0usize;
        for b in rets {
            let mut saw_discard = false;
            let mut blocked = false;
            let mut always_true = false;
            let mut conds: Vec<V> = Vec::new();
            let mut discards = 0usize;
            let mut active_discards = 0usize;
            for &id in &self.blocks[b].body {
                match &self.insts[id as usize].op {
                    Op::Call(f, args) if *f == discard_fn && args.len() >= 2 => {
                        discards += 1;
                        let c = args[1];
                        match self.int_value(c) {
                            Some(0) => {}
                            Some(_) => {
                                saw_discard = true;
                                active_discards += 1;
                                always_true = true;
                            }
                            None => {
                                saw_discard = true;
                                active_discards += 1;
                                if !always_true && !conds.contains(&c) {
                                    conds.push(c);
                                }
                            }
                        }
                    }
                    op if saw_discard => {
                        let has_effect = match op {
                            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                            Op::Call(cf, _) => {
                                let name = &self.funcs[*cf as usize].name;
                                name.contains("Store")
                                    || name.contains("atomic")
                                    || name.contains("Counter")
                                    || name.contains("barrier")
                                    || name.contains("wave")
                                    || name.contains("quad")
                                    || name.contains("isHelperLane")
                            }
                            _ => false,
                        };
                        if has_effect {
                            blocked = true;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if blocked {
                continue;
            }
            stripped += discards;
            active_stripped += active_discards;
            plan.push(Deferred {
                block: b,
                always_true,
                conds,
                discards,
            });
        }
        // Leave CFG untouched if no return block had an active discard stripped
        // (preserves entry-block `quad_mask` shaders) or fewer than two
        // returns could be unified.
        if active_stripped == 0 || plan.len() < 2 {
            return 0;
        }
        let exit = self.new_block();
        let i1t = self.int(1);
        let killed = self.phi(exit, i1t);
        let mut incoming = Vec::with_capacity(plan.len());
        for d in plan {
            if d.discards > 0 {
                self.blocks[d.block].body.retain(|&id| {
                    !matches!(&self.insts[id as usize].op, Op::Call(f, _) if *f == discard_fn)
                });
            }
            let cond = if d.always_true {
                self.bool(true)
            } else if d.conds.is_empty() {
                self.bool(false)
            } else {
                let mut acc = d.conds[0];
                for &c in &d.conds[1..] {
                    acc = self.bin(d.block, Bin::Or, acc, c);
                }
                acc
            };
            incoming.push((cond, d.block));
            self.terminate(d.block, Term::Br(exit));
        }
        self.set_phi(killed, incoming);
        let opcode = self.i32(82);
        self.call(exit, V::Func(discard_fn), vec![opcode, killed]);
        self.terminate(exit, Term::Ret);
        stripped
    }

    /// A block that branches back to two loop headers (the inner loop's,
    /// and the outer's: "continue the outer loop" from inside the inner one)
    /// gets a latch block of its own for the outer loop, so each loop has
    /// one. dxil-spirv's structurizer never finished on a compute program
    /// with such a block. Returns whether any latch was split.
    fn split_shared_latches(&mut self, rpo: &[usize], idom: &[usize]) -> bool {
        let mut changed = false;
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &u in rpo {
            let Some(Term::CondBr(c, t, f)) = self.blocks[u].term else { continue };
            if t == f || !dominates(t, u) || !dominates(f, u) {
                continue;
            }
            // The outer header dominates the inner one.
            let outer_is_t = dominates(t, f);
            let outer = if outer_is_t { t } else { f };
            let latch = self.new_block();
            self.terminate(latch, Term::Br(outer));
            for p in self.blocks[outer].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == u) {
                        x.1 = latch;
                    }
                }
            }
            self.blocks[u].term = Some(if outer_is_t {
                Term::CondBr(c, latch, f)
            } else {
                Term::CondBr(c, t, latch)
            });
            changed = true;
        }
        changed
    }

    /// A loop header reached by two or more back edges ("continue" from
    /// two places) gets one latch block they all go through, as DXC's loops
    /// have (LLVM's loop-simplify). dxil-spirv's structurizer never finished
    /// on compute programs with such a header (the title's
    /// irradiance cache shading).
    fn unify_latches(&mut self, rpo: &[usize], preds: &[Vec<usize>], idom: &[usize]) {
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &h in rpo {
            let mut back: Vec<usize> = preds[h].iter().copied().filter(|&u| dominates(h, u)).collect();
            back.sort_unstable();
            back.dedup();
            if back.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            self.terminate(latch, Term::Br(h));
            for p in self.blocks[h].phis.clone() {
                let ty = self.insts[p as usize].ty;
                let Op::Phi(incoming) = self.insts[p as usize].op.clone() else { continue };
                let (round, mut kept): (Vec<_>, Vec<_>) = incoming.into_iter().partition(|x| back.contains(&x.1));
                let Some(&(first, _)) = round.first() else { continue };
                let v = if round.iter().all(|x| x.0 == first) {
                    first
                } else {
                    let q = self.phi(latch, ty);
                    self.set_phi(q, round);
                    q
                };
                kept.push((v, latch));
                self.set_phi(V::Inst(p), kept);
            }
            let to = |b: usize| if b == h { latch } else { b };
            for &u in &back {
                self.blocks[u].term = match self.blocks[u].term {
                    Some(Term::Br(t)) => Some(Term::Br(to(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, to(t), to(f))),
                    other => other,
                };
            }
        }
    }

    /// Reverse postorder from the entry, predecessors, immediate dominators
    /// (Cooper, Harvey and Kennedy; `usize::MAX` for unreachable blocks).
    fn analyze(&self) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let rpo = post;
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        (rpo, preds, idom)
    }

    pub fn write(&self) -> Vec<u8> {
        let est_words = self
            .insts
            .len()
            .saturating_mul(4)
            .saturating_add(self.consts.len().saturating_mul(2))
            .saturating_add(self.mds.len().saturating_mul(4))
            .saturating_add(256);
        let mut w = Writer::with_capacity(est_words);
        // Reusable scratch buffer for variable-length records across all blocks.
        let mut r: Vec<u64> = Vec::with_capacity(16);
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            r.clear();
            r.extend([id, 0xFFFF_FFFF]);
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    r.clear();
                    r.push(0);
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record_bytes(19, &[], n.as_bytes());
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    r.clear();
                    r.extend([0, u64::from(ret.0)]);
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record_bytes(2, &[], b"dxil-ms-dx");
        // (DXC's layout for native 16-bit types where the module has them)
        let layout: &[u8] = if self.native16 {
            b"e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64"
        } else {
            b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"
        };
        w.record_bytes(3, &[], layout);
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (1, first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    r.clear();
                    r.extend(ids.iter().map(|&i| const_id(i)));
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.is_empty() && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
                // Not into the latch of another loop: one block would close
                // two loops (see `split_shared_latches`).
                && !succs(*p).iter().any(|&s| s != b && pos[s] <= pos[*p])
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record_bytes(1, &[], s.as_bytes()),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    r.clear();
                    r.extend(ops.iter().map(|o| o.map_or(0, |m| u64::from(m.0) + 1)));
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record_bytes(4, &[], name.as_bytes());
            r.clear();
            r.extend(nodes.iter().map(|m| u64::from(m.0)));
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            w.record_bytes(6, &[id as u64], kind.as_bytes());
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            w.record_bytes(1, &[i as u64], name.as_bytes());
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => w.record(2, &[rel(*a), rel(*b), *op as u64]),
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

fn map_operands(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| f(&mut x.0)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn with_capacity(words: usize) -> Self {
        Self {
            words: Vec::with_capacity(words),
            cur: 0,
            bits: 0,
            stack: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    #[inline]
    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width <= 32 && (width == 64 || v >> width == 0));
        self.cur |= v << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        if v < hi {
            self.emit(v, width);
            return;
        }
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    /// An unabbreviated record with `prefix` operands followed by raw bytes
    /// encoded as VBR6 operands (bit-exact with `chars()` without allocating).
    fn record_bytes(&mut self, code: u64, prefix: &[u64], bytes: &[u8]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr((prefix.len() + bytes.len()) as u64, 6);
        for &o in prefix {
            self.vbr(o, 6);
        }
        for &b in bytes {
            self.vbr(u64::from(b), 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod fx_tests {
    use super::*;

    #[test]
    fn writer_record_bytes_and_finish_match_reference() {
        let payloads: &[(&[u64], &[u8])] = &[
            (&[], b""),
            (&[], b"dxil-ms-dx"),
            (&[0], b"dbg"),
            (&[42, 999], b"dx.op.rawBufferLoad.i32"),
            (
                &[],
                b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        ];
        for &(prefix, bytes) in payloads {
            let mut w_new = Writer::with_capacity(16);
            w_new.enter(MODULE_BLOCK, 3);
            w_new.record_bytes(6, prefix, bytes);
            w_new.exit();
            let got = w_new.finish();

            let mut w_ref = Writer::default();
            w_ref.enter(MODULE_BLOCK, 3);
            let mut ops = prefix.to_vec();
            ops.extend(bytes.iter().map(|&b| u64::from(b)));
            w_ref.record(6, &ops);
            w_ref.exit();
            w_ref.align();
            let expected: Vec<u8> = w_ref.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn primitive_type_cache_preserves_insertion_order_and_single_latches() {
        let mut m = Module::default();
        let f = m.float();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let i8t = m.int(8);
        let void = m.void();
        assert_eq!(m.types, vec![TypeDef::Float, TypeDef::Int(32), TypeDef::Int(1), TypeDef::Int(8), TypeDef::Void]);
        assert_eq!(m.float(), f);
        assert_eq!(m.int(32), i32t);
        assert_eq!(m.int(1), i1t);
        assert_eq!(m.int(8), i8t);
        assert_eq!(m.void(), void);

        // Nested loop with shared latch (triggers split_shared_latches + unify_latches).
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let outer = m.new_block();
        let inner = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let zero = m.i32(0);
        let one = m.i32(1);
        let p_outer = m.phi(outer, i32t);
        let p_inner = m.phi(inner, i32t);
        let next = m.bin(latch, Bin::Add, p_inner, one);
        let c1 = m.cmp(latch, pred::IULT, next, one);
        let c2 = m.cmp(outer, pred::EQ, p_outer, zero);
        m.terminate(entry, Term::Br(outer));
        m.terminate(outer, Term::CondBr(c2, inner, exit));
        m.terminate(inner, Term::Br(latch));
        m.terminate(latch, Term::CondBr(c1, inner, outer));
        m.terminate(exit, Term::Ret);
        m.set_phi(p_outer, vec![(zero, entry), (next, latch)]);
        m.set_phi(p_inner, vec![(p_outer, outer), (next, latch)]);

        m.single_latches();
        let bytes = m.write();
        assert!(bytes.starts_with(b"BC\xC0\xDE"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_module_with_discard() -> (Module, V) {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        let _ = m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let i32t = m.int(32);
        let i1t = m.int(1);
        let discard_ty = m.func_ty(void, vec![i32t, i1t]);
        let _ = m.ptr(discard_ty);
        let discard = m.function("dx.op.discard", discard_ty, Some(Attr::NoUnwind), false);
        (m, discard)
    }

    fn declare_void_fn(m: &mut Module, name: &str) -> V {
        let void = m.void();
        let fty = m.func_ty(void, vec![]);
        let _ = m.ptr(fty);
        m.function(name, fty, Some(Attr::NoUnwind), false)
    }

    fn reachable_rets(m: &Module) -> Vec<usize> {
        let (rpo, _, _) = m.analyze();
        rpo.into_iter()
            .filter(|&b| matches!(m.blocks[b].term, Some(Term::Ret)))
            .collect()
    }

    #[test]
    fn unify_pixel_discards_merges_multi_ret_and_combines_conds() {
        let (mut m, discard) = make_module_with_discard();
        let store_out = declare_void_fn(&mut m, "dx.op.storeOutput.f32");
        let entry = m.new_block();
        let early = m.new_block();
        let mid = m.new_block();
        let normal = m.new_block();
        let op82 = m.i32(82);
        let zero = m.i32(0);
        let one = m.i32(1);
        let c1 = m.cmp(entry, pred::EQ, zero, one);
        let c2 = m.cmp(entry, pred::NE, zero, one);
        m.terminate(entry, Term::CondBr(c1, early, mid));

        // Early return with unconditional discard + another discard (short-circuits to true).
        let t = m.bool(true);
        m.call(early, discard, vec![op82, c1]);
        m.call(early, discard, vec![op82, t]);
        m.terminate(early, Term::Ret);

        // Mid block branches to either normal or conditional-discard return.
        let cond_ret = m.new_block();
        m.terminate(mid, Term::CondBr(c2, cond_ret, normal));
        // Duplicate condition + distinct condition + storeOutput after discard (allowed).
        m.call(cond_ret, discard, vec![op82, c1]);
        m.call(cond_ret, discard, vec![op82, c1]);
        m.call(cond_ret, discard, vec![op82, c2]);
        m.call(cond_ret, store_out, vec![]);
        m.terminate(cond_ret, Term::Ret);

        // Normal return with storeOutput and no discard.
        m.call(normal, store_out, vec![]);
        m.terminate(normal, Term::Ret);

        let stripped = m.unify_pixel_discards();
        assert_eq!(stripped, 5);
        let rets = reachable_rets(&m);
        assert_eq!(rets.len(), 1);
        let exit = rets[0];
        assert_eq!(m.blocks[exit].phis.len(), 1);
        let phi_id = m.blocks[exit].phis[0];
        match &m.insts[phi_id as usize].op {
            Op::Phi(inc) => {
                assert_eq!(inc.len(), 3);
                // `early` short-circuited to `true` (-1)
                let early_val = inc.iter().find(|&&(_, b)| b == early).unwrap().0;
                assert_eq!(m.int_value(early_val), Some(-1));
                // `normal` has `false` (0)
                let normal_val = inc.iter().find(|&&(_, b)| b == normal).unwrap().0;
                assert_eq!(m.int_value(normal_val), Some(0));
                // `cond_ret` combined c1 | c2 via Bin::Or
                let cond_val = inc.iter().find(|&&(_, b)| b == cond_ret).unwrap().0;
                let V::Inst(or_id) = cond_val else { panic!("expected Or inst") };
                assert!(matches!(m.insts[or_id as usize].op, Op::Bin(Bin::Or, a, b) if a == c1 && b == c2));
            }
            other => panic!("expected Phi, got {other:?}"),
        }
        // `exit` calls dx.op.discard(82, killed)
        assert_eq!(m.blocks[exit].body.len(), 1);
        assert!(!m.write().is_empty());
    }

    #[test]
    fn unify_pixel_discards_single_ret_is_noop() {
        let (mut m, discard) = make_module_with_discard();
        let entry = m.new_block();
        let op82 = m.i32(82);
        let t = m.bool(true);
        m.call(entry, discard, vec![op82, t]);
        m.terminate(entry, Term::Ret);

        assert_eq!(m.unify_pixel_discards(), 0);
        assert_eq!(m.blocks.len(), 1);
        assert_eq!(m.blocks[entry].body.len(), 1);
    }

    #[test]
    fn unify_pixel_discards_entry_only_discard_is_noop() {
        let (mut m, discard) = make_module_with_discard();
        let entry = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let op82 = m.i32(82);
        let z = m.i32(0);
        let c = m.cmp(entry, pred::EQ, z, z);
        // Entry-block discard (like quad_mask), neither Ret block discards.
        m.call(entry, discard, vec![op82, c]);
        m.terminate(entry, Term::CondBr(c, b1, b2));
        m.terminate(b1, Term::Ret);
        m.terminate(b2, Term::Ret);

        assert_eq!(m.unify_pixel_discards(), 0);
        assert_eq!(m.blocks.len(), 3);
        assert_eq!(reachable_rets(&m).len(), 2);
    }

    #[test]
    fn unify_pixel_discards_skips_blocks_with_post_discard_effects() {
        let (mut m, discard) = make_module_with_discard();
        let uav_store = declare_void_fn(&mut m, "dx.op.rawBufferStore.i32");
        let wave_op = declare_void_fn(&mut m, "dx.op.waveActiveBallot");
        let entry = m.new_block();
        let b_uav = m.new_block();
        let b_mid = m.new_block();
        let b_wave = m.new_block();
        let b_clean_discard = m.new_block();
        let b_mid2 = m.new_block();
        let b_normal = m.new_block();
        let op82 = m.i32(82);
        let z = m.i32(0);
        let c = m.cmp(entry, pred::EQ, z, z);
        let t = m.bool(true);

        m.terminate(entry, Term::CondBr(c, b_uav, b_mid));
        m.call(b_uav, discard, vec![op82, t]);
        m.call(b_uav, uav_store, vec![]);
        m.terminate(b_uav, Term::Ret);

        m.terminate(b_mid, Term::CondBr(c, b_wave, b_mid2));
        m.call(b_wave, discard, vec![op82, t]);
        m.call(b_wave, wave_op, vec![]);
        m.terminate(b_wave, Term::Ret);

        m.terminate(b_mid2, Term::CondBr(c, b_clean_discard, b_normal));
        m.call(b_clean_discard, discard, vec![op82, t]);
        m.terminate(b_clean_discard, Term::Ret);
        m.terminate(b_normal, Term::Ret);

        let stripped = m.unify_pixel_discards();
        assert_eq!(stripped, 1);
        assert!(matches!(m.blocks[b_uav].term, Some(Term::Ret)));
        assert_eq!(m.blocks[b_uav].body.len(), 2);
        assert!(matches!(m.blocks[b_wave].term, Some(Term::Ret)));
        assert_eq!(m.blocks[b_wave].body.len(), 2);
        assert!(matches!(m.blocks[b_clean_discard].term, Some(Term::Br(_))));
        assert!(matches!(m.blocks[b_normal].term, Some(Term::Br(_))));
        assert_eq!(reachable_rets(&m).len(), 3);
        assert!(!m.write().is_empty());
    }

    #[test]
    fn unify_pixel_discards_handles_const_one_and_const_false_edge_cases() {
        // Case 1: Only `discard(false)` in ret blocks -> no-op (no dummy exit).
        {
            let (mut m, discard) = make_module_with_discard();
            let entry = m.new_block();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let op82 = m.i32(82);
            let z = m.i32(0);
            let c = m.cmp(entry, pred::EQ, z, z);
            let f = m.bool(false);
            m.terminate(entry, Term::CondBr(c, b1, b2));
            m.call(b1, discard, vec![op82, f]);
            m.terminate(b1, Term::Ret);
            m.terminate(b2, Term::Ret);
            assert_eq!(m.unify_pixel_discards(), 0);
            assert_eq!(m.blocks.len(), 3);
        }
        // Case 2: `discard(false)` before a UAV store does not falsely block,
        // and `int_const(i1, 1)` short-circuits as `always_true`.
        {
            let (mut m, discard) = make_module_with_discard();
            let uav_store = declare_void_fn(&mut m, "dx.op.rawBufferStore.i32");
            let entry = m.new_block();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let op82 = m.i32(82);
            let z = m.i32(0);
            let c = m.cmp(entry, pred::EQ, z, z);
            let f = m.bool(false);
            let i1t = m.int(1);
            let pos_one = m.int_const(i1t, 1);
            m.terminate(entry, Term::CondBr(c, b1, b2));
            m.call(b1, discard, vec![op82, f]);
            m.call(b1, uav_store, vec![]);
            m.terminate(b1, Term::Ret);
            m.call(b2, discard, vec![op82, c]);
            m.call(b2, discard, vec![op82, pos_one]);
            m.terminate(b2, Term::Ret);
            assert_eq!(m.unify_pixel_discards(), 3);
            let rets = reachable_rets(&m);
            assert_eq!(rets.len(), 1);
            let exit = rets[0];
            let phi_id = m.blocks[exit].phis[0];
            match &m.insts[phi_id as usize].op {
                Op::Phi(inc) => {
                    assert_eq!(m.int_value(inc.iter().find(|&&(_, b)| b == b1).unwrap().0), Some(0));
                    assert_eq!(m.int_value(inc.iter().find(|&&(_, b)| b == b2).unwrap().0), Some(-1));
                }
                other => panic!("expected Phi, got {other:?}"),
            }
            assert!(!m.write().is_empty());
        }
    }

    /// `LARP_ADDR_FOLD`'s bounds (`Module::upper_bound`): what each form
    /// lets through, and nothing below 2^32 - 1 for a value it cannot see
    /// into.
    #[test]
    fn upper_bounds_follow_what_a_value_is_made_of() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let b = m.new_block();
        // An i32 the module cannot see into (a load's result, say).
        let read_ty = m.func_ty(i32t, vec![]);
        let _ = m.ptr(read_ty);
        let read = m.function("dx.op.read", read_ty, Some(Attr::ReadOnly), false);
        let x = m.call(b, read, vec![]);
        let y = m.call(b, read, vec![]);
        let any = u64::from(u32::MAX);
        assert_eq!(m.upper_bound(x), any);
        let k = |m: &mut Module, v: u32| m.i32(v);
        let (k5, k2, kff, k4) = (k(&mut m, 5), k(&mut m, 2), k(&mut m, 0xff), k(&mut m, 4));
        assert_eq!(m.upper_bound(kff), 0xff);
        let minus = k(&mut m, u32::MAX - 3);
        assert_eq!(m.upper_bound(minus), u64::from(u32::MAX - 3));
        // (x >> 5) << 2, as a slot's byte is made.
        let s = m.bin(b, Bin::LShr, x, k5);
        let s = m.bin(b, Bin::Shl, s, k2);
        assert_eq!(m.upper_bound(s), (u64::from(u32::MAX) >> 5) << 2);
        // A shift that may push bits out says nothing.
        let wide = m.bin(b, Bin::Shl, x, k4);
        assert_eq!(m.upper_bound(wide), any);
        // A mask, a sum that cannot pass 2^32, and one that may.
        let masked = m.bin(b, Bin::And, y, kff);
        assert_eq!(m.upper_bound(masked), 0xff);
        let sum = m.bin(b, Bin::Add, masked, k4);
        assert_eq!(m.upper_bound(sum), 0x103);
        let over = m.bin(b, Bin::Add, x, k4);
        assert_eq!(m.upper_bound(over), any);
        let either = m.bin(b, Bin::Or, masked, k4);
        assert_eq!(m.upper_bound(either), 0xff);
        // A select: the larger arm.
        let c = m.cmp(b, pred::EQ, x, y);
        let sel = m.select(b, c, masked, s);
        assert_eq!(m.upper_bound(sel), (u64::from(u32::MAX) >> 5) << 2);
        // UMin (`dx.op.binary.i32` 40) and UMax (39).
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let _ = m.ptr(bin_ty);
        let binary = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let (o40, o39, last) = (k(&mut m, 40), k(&mut m, 39), k(&mut m, 0x1f_ffff));
        let umin = m.call(b, binary, vec![o40, x, last]);
        assert_eq!(m.upper_bound(umin), 0x1f_ffff);
        let umax = m.call(b, binary, vec![o39, masked, last]);
        assert_eq!(m.upper_bound(umax), 0x1f_ffff);
        // Division: by a constant not 0 only (DXIL's quotient by 0 is 2^32 - 1).
        let zero = k(&mut m, 0);
        let q = m.bin(b, Bin::UDiv, masked, k4);
        assert_eq!(m.upper_bound(q), 0xff / 4);
        let q0 = m.bin(b, Bin::UDiv, masked, zero);
        assert_eq!(m.upper_bound(q0), any);
        let r = m.bin(b, Bin::URem, x, k4);
        assert_eq!(m.upper_bound(r), 3);
        // A narrower integer widened.
        let byte = m.cast(b, Cast::Trunc, x, i8t);
        let wide = m.cast(b, Cast::ZExt, byte, i32t);
        assert_eq!(m.upper_bound(wide), 0xff);
        let signed = m.cast(b, Cast::SExt, byte, i32t);
        assert_eq!(m.upper_bound(signed), any);
    }

    /// `LARP_RDNA_FLOAT`'s constants (`Module::float_value`): as the
    /// lowering makes them, with a source's modifiers.
    #[test]
    fn float_values_as_the_lowering_makes_them() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let b = m.new_block();
        let half = m.f32(0.5f32.to_bits());
        assert_eq!(m.float_value(half), Some(0.5));
        let bits = m.i32((-2.0f32).to_bits());
        let as_float = m.cast(b, Cast::Bitcast, bits, f32t);
        assert_eq!(m.float_value(as_float), Some(-2.0));
        let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
        let _ = m.ptr(un_ty);
        let unary = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
        let six = m.i32(6);
        let abs = m.call(b, unary, vec![six, as_float]);
        assert_eq!(m.float_value(abs), Some(2.0));
        let minus_zero = m.f32(0x8000_0000);
        let neg = m.bin(b, Bin::Sub, minus_zero, abs);
        assert_eq!(m.float_value(neg), Some(-2.0));
        // Not a constant: another unary, a float of no constant.
        let seven = m.i32(7);
        let other = m.call(b, unary, vec![seven, as_float]);
        assert_eq!(m.float_value(other), None);
        let one = m.f32(1.0f32.to_bits());
        let sub = m.bin(b, Bin::Sub, one, abs);
        assert_eq!(m.float_value(sub), None);
        assert_eq!(m.float_value(bits), None);
    }
}
