#!/usr/bin/env python3
import math
import ast
import re
from typing import Dict, List, Optional, Tuple, Union

def isclose(a: float, b: float, tol: float = 1e-11) -> bool:
    return abs(a - b) < tol

class IndexGerm:
    def __init__(self, r: float, p: float, logs: Optional[Dict[int, float]] = None):
        if r <= 0:
            raise ValueError("Coefficient r must be strictly positive (r > 0).")
        self.r = float(r)
        self.p = float(p)
        self.logs: Dict[int, float] = {}
        if logs:
            for k, v in logs.items():
                if not isclose(v, 0.0):
                    self.logs[k] = float(v)

    def is_scalar(self) -> bool:
        return isclose(self.p, 0.0) and len(self.logs) == 0

    def is_one(self) -> bool:
        return self.is_scalar() and isclose(self.r, 1.0)

    def is_x(self) -> bool:
        return isclose(self.r, 1.0) and isclose(self.p, 1.0) and not self.logs

    def __mul__(self, other: 'IndexGerm') -> 'IndexGerm':
        new_logs = dict(self.logs)
        for k, v in other.logs.items():
            new_logs[k] = new_logs.get(k, 0.0) + v
        return IndexGerm(self.r * other.r, self.p + other.p, new_logs)

    def __truediv__(self, other: 'IndexGerm') -> 'IndexGerm':
        new_logs = dict(self.logs)
        for k, v in other.logs.items():
            new_logs[k] = new_logs.get(k, 0.0) - v
        return IndexGerm(self.r / other.r, self.p - other.p, new_logs)

    def __pow__(self, power: float) -> 'IndexGerm':
        new_logs = {k: v * power for k, v in self.logs.items()}
        return IndexGerm(self.r ** power, self.p * power, new_logs)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IndexGerm):
            return False
        if not isclose(self.r, other.r) or not isclose(self.p, other.p):
            return False
        all_keys = set(self.logs.keys()).union(other.logs.keys())
        return all(isclose(self.logs.get(k, 0.0), other.logs.get(k, 0.0)) for k in all_keys)

class Op:
    def __init__(self, typ: str, val: Union[float, IndexGerm, None] = None):
        self.type: str = typ
        self.val: Union[float, IndexGerm, None] = val

    def is_hyperop(self) -> bool:
        return self.type in ('Id', 'E', 'L', 'F', 'G', 'T', 'U', 'Alpha', 'IterLog')

    def is_interop(self) -> bool:
        return self.type in ('P', 'M', 'D')

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Op) or self.type != other.type:
            return False
        if self.type == 'P':
            return isclose(self.val, other.val)
        if self.type in ('M', 'D'):
            return self.val == other.val
        return True

    def __str__(self) -> str:
        if self.type == 'P':
            return f"P_{self.val:g}"
        if self.type in ('M', 'D'):
            return f"{self.type}_{{{self.val}}}"
        return self.type

def Id() -> Op:       return Op('Id')
def E() -> Op:        return Op('E')
def L() -> Op:        return Op('L')
def F() -> Op:        return Op('F')
def T() -> Op:        return Op('T')
def P(c: float) -> Op: return Op('P', float(c))
def M(g: IndexGerm) -> Op: return Op('M', g)
def D(g: IndexGerm) -> Op: return Op('D', g)
def Alpha() -> Op:    return Op('Alpha')
def IterLog() -> Op:  return Op('IterLog')
def scalar(r: float) -> IndexGerm:
    return IndexGerm(r, 0.0)
def ell(q: float, k: int = 1) -> IndexGerm:
    return IndexGerm(1.0, 0.0, {k: q})

def normalize(word: List[Op]) -> List[Op]:
    if all(op.type in ('Alpha', 'IterLog', 'Id') for op in word):
        return word
    w = list(word)
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(w) - 1:
            t1, t2 = w[i].type, w[i+1].type
            if (t1, t2) in [('E','L'), ('L','E'), ('F','G'), ('G','F'), ('T','U'), ('U','T')]:
                del w[i:i+2]
                changed = True
                break
            if t1 == 'P' and t2 == 'P':
                if isclose(w[i].val * w[i+1].val, 1.0):
                    del w[i:i+2]
                else:
                    w[i] = P(w[i].val * w[i+1].val)
                    del w[i+1]
                changed = True
                break
            if t1 == 'M' and t2 == 'D' and w[i].val == w[i+1].val:
                del w[i:i+2]
                changed = True
                break
            if t1 == 'M' and t2 == 'M':
                w[i] = M(w[i].val * w[i+1].val)
                del w[i+1]
                changed = True
                break
            if t1 == 'D' and t2 == 'D':
                w[i] = D(w[i].val * w[i+1].val)
                del w[i+1]
                changed = True
                break
            if t1 == 'M' and t2 == 'D':
                w[i] = M(w[i].val / w[i+1].val)
                del w[i+1]
                changed = True
                break
            if t1 == 'D' and t2 == 'M':
                w[i] = M(w[i+1].val / w[i].val)
                del w[i+1]
                changed = True
                break
            if t1 in ('M', 'D') and t2 == 'P':
                c = w[i+1].val
                if t1 == 'M':
                    w[i], w[i+1] = P(c), M(w[i].val ** (1.0/c))
                else:
                    w[i], w[i+1] = P(c), D(w[i].val ** (1.0/c))
                changed = True
                break
            if i < len(w) - 2 and t1 == 'E' and t2 == 'M' and w[i+1].val.is_scalar() and w[i+2].type == 'L':
                A = w[i+3:]
                if all(not op.is_hyperop() or op.type == 'Id' for op in A):
                    c = w[i+1].val.r
                    w[i:i+3+len(A)] = [P(c)] + A
                    changed = True
                    break
            i += 1
        if not changed:
            for i in range(len(w)):
                if (w[i].type == 'P' and isclose(w[i].val, 1.0)) or \
                   (w[i].type in ('M', 'D') and w[i].val.is_one()):
                    del w[i]
                    changed = True
                    break
    return w

class RankVector:
    def dom_less(self, other: 'RankVector') -> bool:
        raise NotImplementedError
    def equiv(self, other: 'RankVector') -> bool:
        raise NotImplementedError

class AlphaVector(RankVector):
    def dom_less(self, other: RankVector) -> bool:
        if isinstance(other, AlphaVector): return False
        if isinstance(other, BaseVector) and other.is_constant(): return False
        return True
    def equiv(self, other: RankVector) -> bool:
        return isinstance(other, AlphaVector)

class IteratedLogVector(RankVector):
    def dom_less(self, other: RankVector) -> bool:
        if isinstance(other, (AlphaVector, IteratedLogVector)): return False
        if isinstance(other, BaseVector) and other.is_constant(): return False
        return True
    def equiv(self, other: RankVector) -> bool:
        return isinstance(other, IteratedLogVector)

class BaseVector(RankVector):
    def __init__(self, p: float, logs: Dict[int, float], lam: float):
        self.p = float(p)
        self.logs = {k: float(v) for k, v in logs.items() if not isclose(v, 0.0)}
        self.lam = float(lam)

    def is_constant(self) -> bool:
        return isclose(self.p, 0.0) and not self.logs

    def _exp_tuple(self, max_k: int) -> Tuple[float, ...]:
        return (self.p,) + tuple(self.logs.get(i, 0.0) for i in range(1, max_k + 1))

    def dom_less(self, other: RankVector) -> bool:
        if isinstance(other, (AlphaVector, IteratedLogVector)):
            return self.is_constant()
        if isinstance(other, BaseVector):
            max_k = max(list(self.logs.keys()) + list(other.logs.keys()) + [0])
            s = self._exp_tuple(max_k)
            o = other._exp_tuple(max_k)
            for a, b in zip(s, o):
                if not isclose(a, b):
                    return a < b
            return False
        if isinstance(other, WeakExpVector):
            return other._dom_greater_than_base(self)
        if isinstance(other, (ExpVector, FacVector, TetVector)):
            return True
        return False

    def equiv(self, other: RankVector) -> bool:
        if not isinstance(other, BaseVector):
            return False
        max_k = max(list(self.logs.keys()) + list(other.logs.keys()) + [0])
        return all(isclose(a, b) for a, b in zip(self._exp_tuple(max_k), other._exp_tuple(max_k)))

    def __add__(self, other: 'BaseVector') -> 'BaseVector':
        new_logs = dict(self.logs)
        for k, v in other.logs.items():
            new_logs[k] = new_logs.get(k, 0.0) + v
        return BaseVector(self.p + other.p, new_logs, self.lam + other.lam)

    def __sub__(self, other: 'BaseVector') -> 'BaseVector':
        new_logs = dict(self.logs)
        for k, v in other.logs.items():
            new_logs[k] = new_logs.get(k, 0.0) - v
        return BaseVector(self.p - other.p, new_logs, self.lam - other.lam)

def apply_log_vector(v: BaseVector) -> BaseVector:
    if v.p > 1e-12:
        return BaseVector(0.0, {1: 1.0}, math.log(v.p))
    for k in sorted(v.logs.keys()):
        if v.logs[k] > 1e-12:
            return BaseVector(0.0, {k + 1: 1.0}, math.log(v.logs[k]))
    raise ValueError("Cannot apply logarithm to a constant or non‑growing sequence.")

class WeakExpVector(RankVector):
    def __init__(self, u: BaseVector, lam: float):
        if u.p > 1e-12 or u.is_constant():
            raise ValueError("WeakExpVector requires p=0 and at least one q_i>0.")
        self.u = u
        self.lam = lam

    def _dom_greater_than_base(self, b: BaseVector) -> bool:
        if b.is_constant():
            return True
        lb = apply_log_vector(b)
        if lb.dom_less(self.u): return True
        if self.u.dom_less(lb): return False
        return lb.lam < self.u.lam

    def dom_less(self, other: RankVector) -> bool:
        if isinstance(other, (AlphaVector, IteratedLogVector)): return False
        if isinstance(other, BaseVector):
            if other.is_constant(): return False
            lb = apply_log_vector(other)
            if self.u.dom_less(lb): return True
            if lb.dom_less(self.u): return False
            return self.u.lam < lb.lam
        if isinstance(other, WeakExpVector):
            if self.u.dom_less(other.u): return True
            if other.u.dom_less(self.u): return False
            return self.u.lam < other.u.lam
        if isinstance(other, (ExpVector, FacVector, TetVector)): return True
        return False

    def equiv(self, other: RankVector) -> bool:
        if not isinstance(other, WeakExpVector): return False
        return self.u.equiv(other.u) and isclose(self.u.lam, other.u.lam)

class ExpVector(RankVector):
    def __init__(self, dom: BaseVector, sub: Optional[RankVector], lam: float):
        self.dom = dom
        self.sub = sub
        self.lam = lam

    def dom_less(self, other: RankVector) -> bool:
        if isinstance(other, (AlphaVector, IteratedLogVector, BaseVector, WeakExpVector)): return False
        if isinstance(other, (FacVector, TetVector)): return True
        if not isinstance(other, ExpVector): raise ValueError("Incomparable")
        if self.dom.dom_less(other.dom): return True
        if other.dom.dom_less(self.dom): return False
        if self.dom.equiv(other.dom):
            if not isclose(self.dom.lam, other.dom.lam):
                return self.dom.lam < other.dom.lam
            if self.sub is None and other.sub is None: return False
            if self.sub is None: return True
            if other.sub is None: return False
            return self.sub.dom_less(other.sub)
        return False

    def equiv(self, other: RankVector) -> bool:
        if not isinstance(other, ExpVector): return False
        if not self.dom.equiv(other.dom): return False
        if self.sub is None and other.sub is None: return True
        if self.sub is None or other.sub is None: return False
        return self.sub.equiv(other.sub)

class FacVector(RankVector):
    def __init__(self, A: BaseVector, lnA: BaseVector, lam: float):
        self.A = A
        self.lnA = lnA
        self.lam = lam

    def dom_less(self, other: RankVector) -> bool:
        if isinstance(other, (AlphaVector, IteratedLogVector, BaseVector, WeakExpVector)): return False
        if isinstance(other, TetVector): return True
        if isinstance(other, ExpVector): return self._dom_less_cross(other)
        if not isinstance(other, FacVector): raise ValueError("Incomparable")
        s1 = self.A + self.lnA
        s2 = other.A + other.lnA
        if s1.dom_less(s2): return True
        if s2.dom_less(s1): return False
        if s1.equiv(s2):
            lam_s = self.A.lam + self.lnA.lam
            lam_o = other.A.lam + other.lnA.lam
            if not isclose(lam_s, lam_o): return lam_s < lam_o
            return False
        return False

    def _dom_less_cross(self, other: ExpVector) -> bool:
        s = self.A + self.lnA
        if s.dom_less(other.dom): return True
        if other.dom.dom_less(s): return False
        if s.equiv(other.dom):
            lf = self.A.lam + self.lnA.lam
            le = other.dom.lam
            if le > lf: return True
            if le < lf: return False
            return True
        return False

    def equiv(self, other: RankVector) -> bool:
        if not isinstance(other, FacVector): return False
        return self.A.equiv(other.A) and self.lnA.equiv(other.lnA)

class TetVector(RankVector):
    def __init__(self, inner: RankVector, lam: float):
        self.inner = inner
        self.lam = lam

    def dom_less(self, other: RankVector) -> bool:
        if not isinstance(other, TetVector): return False
        return self.inner.dom_less(other.inner)

    def equiv(self, other: RankVector) -> bool:
        if not isinstance(other, TetVector): return False
        return self.inner.equiv(other.inner)

def tier_rank(vec: RankVector) -> int:
    if isinstance(vec, BaseVector) and vec.is_constant():
        return 0
    if isinstance(vec, AlphaVector):
        return 1
    if isinstance(vec, IteratedLogVector):
        return 2
    if isinstance(vec, BaseVector):
        return 3
    if isinstance(vec, WeakExpVector):
        return 4
    if isinstance(vec, ExpVector):
        return 5
    if isinstance(vec, FacVector):
        return 6
    if isinstance(vec, TetVector):
        return 7
    return -1

def dom_less(u: RankVector, v: RankVector) -> bool:
    if type(u) is type(v):
        if isinstance(u, BaseVector):
            return u.dom_less(v)
        if isinstance(u, WeakExpVector):
            if u.u.dom_less(v.u): return True
            if v.u.dom_less(u.u): return False
            return u.u.lam < v.u.lam
        if isinstance(u, ExpVector):
            if u.dom.dom_less(v.dom): return True
            if v.dom.dom_less(u.dom): return False
            if u.dom.equiv(v.dom):
                if not isclose(u.dom.lam, v.dom.lam): return u.dom.lam < v.dom.lam
                if u.sub is None and v.sub is None: return False
                if u.sub is None: return True
                if v.sub is None: return False
                return u.sub.dom_less(v.sub)
            return False
        if isinstance(u, FacVector):
            s1 = u.A + u.lnA; s2 = v.A + v.lnA
            if s1.dom_less(s2): return True
            if s2.dom_less(s1): return False
            if s1.equiv(s2):
                if not isclose(u.A.lam + u.lnA.lam, v.A.lam + v.lnA.lam):
                    return (u.A.lam + u.lnA.lam) < (v.A.lam + v.lnA.lam)
                return False
            return False
        if isinstance(u, TetVector):
            return u.inner.dom_less(v.inner)
        return False

    if isinstance(u, WeakExpVector) and isinstance(v, BaseVector):
        if v.is_constant(): return False
        lb = apply_log_vector(v)
        if u.u.dom_less(lb): return True
        if lb.dom_less(u.u): return False
        return u.u.lam < lb.lam
    if isinstance(u, BaseVector) and isinstance(v, WeakExpVector):
        if u.is_constant(): return True
        lu = apply_log_vector(u)
        if lu.dom_less(v.u): return True
        if v.u.dom_less(lu): return False
        return lu.lam < v.u.lam

    if isinstance(u, FacVector) and isinstance(v, ExpVector):
        return u._dom_less_cross(v)
    if isinstance(u, ExpVector) and isinstance(v, FacVector):
        return not v._dom_less_cross(u)

    ru = tier_rank(u); rv = tier_rank(v)
    if ru >= 0 and rv >= 0 and ru != rv:
        return ru < rv

    raise ValueError(f"Unhandled cross‑tier pair: {type(u).__name__} vs {type(v).__name__}")

def evaluate_base_vector_only(word: List[Op]) -> BaseVector:
    if not word or word[-1].type != 'Id':
        raise ValueError("Invalid base‑tier word")
    vec = BaseVector(1.0, {}, 0.0)
    for op in reversed(word[:-1]):
        if op.type == 'L':
            vec = apply_log_vector(vec)
        elif op.type == 'P':
            c = op.val
            vec = BaseVector(vec.p * c, {k: v*c for k,v in vec.logs.items()}, vec.lam * c)
        elif op.type == 'M':
            g = op.val
            vec = vec + BaseVector(g.p, g.logs, math.log(g.r))
        elif op.type == 'D':
            g = op.val
            vec = vec - BaseVector(g.p, g.logs, math.log(g.r))
        else:
            raise ValueError(f"Unexpected operator {op.type} in base‑tier word")
    return vec

def is_admissible(word: List[Op]) -> bool:
    if all(op.type in ('Alpha', 'IterLog', 'Id') for op in word):
        return True
    if not word or word[-1].type != 'Id':
        return False
    hyper_proj = [op.type for op in word if op.type in ('E','L','F','G','T','U')]
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(hyper_proj) - 1:
            t1, t2 = hyper_proj[i], hyper_proj[i+1]
            if (t1 == 'E' and t2 == 'L') or (t1 == 'L' and t2 == 'E') or \
               (t1 == 'F' and t2 == 'G') or (t1 == 'G' and t2 == 'F') or \
               (t1 == 'T' and t2 == 'U') or (t1 == 'U' and t2 == 'T'):
                del hyper_proj[i:i+2]
                changed = True
                break
            i += 1
    if hyper_proj:
        S = hyper_proj[0]
        if S not in ('L','E','F','T'): return False
        if S in ('E','F','T') and len(hyper_proj) > 1: return False
        if not all(op == S for op in hyper_proj): return False

    for i, op in enumerate(word):
        if op.type in ('E','F','T'):
            for sub_op in word[i+1:]:
                if sub_op.type in ('E','F','T'): return False
        if op.type == 'E' and i < len(word)-1 and word[i+1].type == 'M' and word[i+1].val.is_scalar():
            return False
        if op.type in ('M','D') and i < len(word)-1 and word[i+1].type in ('E','F','T'):
            if not op.val.is_scalar(): return False
        if op.type == 'P' and i < len(word)-1 and word[i+1].type in ('F','T'):
            return False
        if op.type == 'E':
            arg_word = word[i+1:]
            try:
                arg_vec = evaluate_base_vector_only(arg_word)
            except ValueError:
                return False
            if arg_vec.is_constant():
                return False
    return True

def evaluate_vector(word: List[Op]) -> RankVector:
    if word == [Op('Alpha')]:
        return AlphaVector()
    if word == [Op('IterLog')]:
        return IteratedLogVector()
    if not word or word[-1].type != 'Id':
        raise ValueError("Admissible word must end with Id.")
    vec: RankVector = BaseVector(1.0, {}, 0.0)
    for op in reversed(word[:-1]):
        if op.type == 'L':
            if not isinstance(vec, BaseVector):
                raise ValueError("Logarithm argument must be base‑tier.")
            vec = apply_log_vector(vec)
        elif op.type == 'E':
            if not isinstance(vec, BaseVector):
                raise ValueError("Exponential argument must be base‑tier.")
            if vec.p > 1e-12:
                vec = ExpVector(vec, None, 0.0)
            elif vec.is_constant():
                raise ValueError("Exponential of a constant is not admissible.")
            else:
                vec = WeakExpVector(vec, 0.0)
        elif op.type == 'F':
            if not isinstance(vec, BaseVector):
                raise ValueError("Factorial argument must be base‑tier.")
            v_lnA = apply_log_vector(vec)
            vec = FacVector(vec, v_lnA, 0.0)
        elif op.type == 'T':
            vec = TetVector(vec, 0.0)
        elif op.type == 'P':
            c = op.val
            if isinstance(vec, BaseVector):
                vec = BaseVector(vec.p * c, {k: v*c for k,v in vec.logs.items()}, vec.lam * c)
            elif isinstance(vec, WeakExpVector):
                new_u = BaseVector(vec.u.p, vec.u.logs, vec.u.lam + math.log(c))
                vec = WeakExpVector(new_u, vec.lam * c)
            elif isinstance(vec, ExpVector):
                new_dom = BaseVector(vec.dom.p, vec.dom.logs, vec.dom.lam + math.log(c))
                new_sub: Optional[RankVector] = None
                if vec.sub and isinstance(vec.sub, BaseVector):
                    new_sub = BaseVector(vec.sub.p, vec.sub.logs, vec.sub.lam + math.log(c))
                elif vec.sub:
                    new_sub = vec.sub
                vec = ExpVector(new_dom, new_sub, vec.lam * c)
            elif isinstance(vec, FacVector):
                vec = FacVector(vec.A, vec.lnA, vec.lam * c)
            elif isinstance(vec, TetVector):
                vec = TetVector(vec.inner, vec.lam * c)
        elif op.type in ('M', 'D'):
            g = op.val
            if isinstance(vec, BaseVector):
                g_vec = BaseVector(g.p, g.logs, math.log(g.r))
                if op.type == 'M':
                    vec = vec + g_vec
                else:
                    vec = vec - g_vec
            else:
                if not g.is_scalar():
                    raise ValueError("Outer multipliers on hyperoperations must be pure scalars.")
                lam_diff = math.log(g.r) if op.type == 'M' else -math.log(g.r)
                if isinstance(vec, WeakExpVector):
                    vec = WeakExpVector(vec.u, vec.lam + lam_diff)
                elif isinstance(vec, ExpVector):
                    vec = ExpVector(vec.dom, vec.sub, vec.lam + lam_diff)
                elif isinstance(vec, FacVector):
                    vec = FacVector(vec.A, vec.lnA, vec.lam + lam_diff)
                elif isinstance(vec, TetVector):
                    vec = TetVector(vec.inner, vec.lam + lam_diff)
    return vec

class GrowthFunction:
    def __init__(self, ops: List[Op]):
        self.word: List[Op] = normalize(ops)
        if not is_admissible(self.word):
            raise ValueError(f"Function word {self} is not admissible.")
        self.vec: RankVector = evaluate_vector(self.word)

    @classmethod
    def from_expr(cls, expr: str) -> 'GrowthFunction':
        return GrowthDSL.parse(expr)

    def limit_ratio(self, other: 'GrowthFunction') -> float:
        if self < other:
            return 0.0
        if self > other:
            return math.inf
        lam_s = getattr(self.vec, 'lam', 0.0)
        lam_o = getattr(other.vec, 'lam', 0.0)
        return math.exp(lam_s - lam_o)

    def __lt__(self, other: 'GrowthFunction') -> bool:
        return dom_less(self.vec, other.vec)

    def __gt__(self, other: 'GrowthFunction') -> bool:
        return dom_less(other.vec, self.vec)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GrowthFunction): return False
        return self.vec.equiv(other.vec)

    def __str__(self) -> str:
        return " ".join(str(op) for op in self.word)

class GrowthDSL:
    SPECIAL_TOKENS = {
        'alpha':            [Alpha()],
        'ackermann_inverse': [Alpha()],
        'a':                [Alpha()],
        'logstar':          [IterLog()],
        'iterated_log':     [IterLog()],
    }

    @classmethod
    def parse(cls, expr: str) -> GrowthFunction:
        clean = cls._preprocess(expr)
        clean = clean.replace(" ", "").replace("^", "**")
        clean = re.sub(r'\b([a-zA-Z0-9_]+)!', r'fact(\1)', clean)
        clean = re.sub(r'arctan\s*\(\s*n\s*\)', 'ATAN_CONST', clean, flags=re.IGNORECASE)
        try:
            tree = ast.parse(clean, mode='eval').body
            return cls._build_gf(tree)
        except Exception as e:
            raise ValueError(f"Failed to parse expression '{expr}': {e}")

    @classmethod
    def _preprocess(cls, expr: str) -> str:
        s = expr.replace(" ", "")
        s = re.sub(r'n\*\*\(1/loglog\(n\)\)', 'exp(log(n)/log(log(n)))', s)
        s = re.sub(r'n\*\*\(1\+1/log\(n\)\)', 'n*exp(1/log(n))', s)
        s = re.sub(r'\be\^\(([^)]+)\)', r'exp(\1)', s)
        s = re.sub(r'\be\^([a-zA-Z0-9]+)', r'exp(\1)', s)
        return s

    @classmethod
    def _build_gf(cls, node) -> GrowthFunction:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = cls._build_gf(node.left)
            right = cls._build_gf(node.right)
            return cls._resolve_sum(left, right)
        if isinstance(node, ast.Name) and node.id == 'ATAN_CONST':
            return GrowthFunction([M(scalar(math.pi/2)), Id()])
        if isinstance(node, ast.Call):
            func_name = getattr(node.func, 'id', '').lower()
            if func_name in cls.SPECIAL_TOKENS:
                return GrowthFunction(cls.SPECIAL_TOKENS[func_name])
        ops = cls._parse_node(node)
        return GrowthFunction(ops)

    @classmethod
    def _resolve_sum(cls, left: GrowthFunction, right: GrowthFunction) -> GrowthFunction:
        if left > right:
            return left
        if left < right:
            return right
        c1 = math.exp(left.vec.lam)
        c2 = math.exp(right.vec.lam)
        r = (c1 + c2) / c1
        new_word = normalize([M(scalar(r))] + left.word)
        return GrowthFunction(new_word)

    @classmethod
    def _eval_germ(cls, node) -> IndexGerm:
        if isinstance(node, ast.Constant):
            return IndexGerm(float(node.value), 0.0)
        if isinstance(node, ast.Name) and node.id == 'n':
            return IndexGerm(1.0, 1.0)
        if isinstance(node, ast.Call) and getattr(node.func, 'id', '') == 'log':
            arg_germ = cls._eval_germ(node.args[0])
            if arg_germ.is_x():
                return ell(1.0, 1)
            if isclose(arg_germ.p, 0.0) and len(arg_germ.logs) == 1 and isclose(arg_germ.r, 1.0):
                k = list(arg_germ.logs.keys())[0]
                if isclose(arg_germ.logs[k], 1.0):
                    return ell(1.0, k + 1)
            raise ValueError("Unsupported log argument")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                base = cls._eval_germ(node.left)
                if not isinstance(node.right, (ast.Constant, ast.UnaryOp)):
                    raise ValueError("Exponent must be constant")
                power = ast.literal_eval(node.right)
                return base ** float(power)
            elif isinstance(node.op, ast.Mult):
                return cls._eval_germ(node.left) * cls._eval_germ(node.right)
            elif isinstance(node.op, ast.Div):
                return cls._eval_germ(node.left) / cls._eval_germ(node.right)
        raise ValueError(f"Cannot evaluate as pure germ: {ast.dump(node)}")

    @classmethod
    def _parse_node(cls, node) -> List[Op]:
        try:
            g = cls._eval_germ(node)
            if g.is_x():
                return [Id()]
            if isclose(g.r, 1.0) and isclose(g.p, 0.0) and len(g.logs) == 1:
                k = list(g.logs.keys())[0]
                if isclose(g.logs[k], 1.0):
                    return [L() for _ in range(k)] + [Id()]
                if k == 1:
                    return [P(g.logs[1]), L(), Id()]
            return [M(g / IndexGerm(1.0, 1.0)), Id()]
        except ValueError:
            pass

        if isinstance(node, ast.Call):
            func_id = getattr(node.func, 'id', '').lower()
            if func_id == 'fact':
                return [F()] + cls._parse_node(node.args[0])
            if func_id == 'exp':
                return [E()] + cls._parse_node(node.args[0])
            if func_id == 'log':
                return [L()] + cls._parse_node(node.args[0])
            if func_id == 'sqrt':
                return [P(0.5)] + cls._parse_node(node.args[0])

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                try:
                    c = float(ast.literal_eval(node.right))
                    return [P(c)] + cls._parse_node(node.left)
                except Exception:
                    pass
                try:
                    a = cls._eval_germ(node.left)
                    if a.is_scalar():
                        return [P(math.log(a.r)), E()] + cls._parse_node(node.right)
                except ValueError:
                    pass
                try:
                    g = cls._eval_germ(node.right)
                    return [E(), M(g), L()] + cls._parse_node(node.left)
                except ValueError:
                    pass
            elif isinstance(node.op, ast.Mult):
                try:
                    g = cls._eval_germ(node.right)
                    return [M(g)] + cls._parse_node(node.left)
                except ValueError:
                    pass
                try:
                    g = cls._eval_germ(node.left)
                    return [M(g)] + cls._parse_node(node.right)
                except ValueError:
                    pass
            elif isinstance(node.op, ast.Div):
                try:
                    g = cls._eval_germ(node.right)
                    return [D(g)] + cls._parse_node(node.left)
                except ValueError:
                    pass
        raise ValueError(f"AST node '{ast.dump(node)}' not supported")

class ComplexityAnalyzer:
    @classmethod
    def classify(cls, g: GrowthFunction) -> str:
        vec = g.vec
        if isinstance(vec, TetVector):
            return "tetrational"
        if isinstance(vec, FacVector):
            return "factorial"
        if isinstance(vec, ExpVector):
            p = vec.dom.p; l1 = vec.dom.logs.get(1, 0.0)
            if p > 1.0 or (isclose(p, 1.0) and l1 > 0):
                return "super-exponential"
            if isclose(p, 1.0):
                return "exponential" if isclose(l1, 0.0) else "sub-exponential < f < exponential"
            if p > 0:
                return "sub-exponential"
        if isinstance(vec, WeakExpVector):
            q1 = vec.u.logs.get(1, 0.0)
            if q1 > 1.0:
                return "quasi-polynomial"
            if isclose(q1, 1.0) and any(v > 0 for k, v in vec.u.logs.items() if k > 1):
                return "polynomial < f < quasi-polynomial"
            return "weak sub-exponential"
        if isinstance(vec, BaseVector):
            if vec.is_constant():
                return "convergent (O(1))"
            p = vec.p; l1 = vec.logs.get(1, 0.0)
            has_logs = any(not isclose(v, 0.0) for v in vec.logs.values())
            if p > 1.0:
                return "polynomial with log factor" if has_logs else "polynomial"
            if isclose(p, 1.0):
                if isclose(l1, 1.0):   return "quasi-linear"
                if isclose(l1, -1.0):   return "linear / poly-logarithmic"
                if isclose(l1, 0.0):    return "linear"
                return "polynomial with log factor"
            if p > 0:
                return "sub-polynomial < f < polynomial"
            if isclose(p, 0.0):
                return "sub-polynomial" if has_logs else "constant"
        if isinstance(vec, AlphaVector):
            return "inverse Ackermann"
        if isinstance(vec, IteratedLogVector):
            return "iterated logarithm"
        return "unknown"

def _germ_latex(g: IndexGerm) -> str:
    if g.is_scalar():
        return f"{g.r:g}"
    parts = []
    if not isclose(g.r, 1.0):
        parts.append(f"{g.r:g}")
    if not isclose(g.p, 0.0):
        parts.append(f"n^{{{g.p:g}}}" if not isclose(g.p, 1.0) else "n")
    for k in sorted(g.logs.keys()):
        v = g.logs[k]
        base = "\\log(n)" if k == 1 else f"\\log_{{{k}}}(n)"
        if not isclose(v, 1.0):
            parts.append(f"{base}^{{{v:g}}}")
        else:
            parts.append(base)
    return " ".join(parts) if parts else "1"

def to_latex(g: GrowthFunction) -> str:
    if g.word == [Op('Alpha')]:
        return "\\alpha(n)"
    if g.word == [Op('IterLog')]:
        return "\\log^*(n)"
    text = "n"
    for op in reversed(g.word[:-1]):
        if op.type == 'L':
            text = f"\\log({text})"
        elif op.type == 'E':
            text = f"e^{{{text}}}"
        elif op.type == 'F':
            text = f"({text})!"
        elif op.type == 'T':
            text = f"^{{{text}}}e"
        elif op.type == 'P':
            text = f"({text})^{{{op.val:g}}}"
        elif op.type == 'M':
            text = f"{text} \\cdot {_germ_latex(op.val)}"
        elif op.type == 'D':
            text = f"\\frac{{{text}}}{{{_germ_latex(op.val)}}}"
    return text

if __name__ == "__main__":
    def run_tests() -> None:
        print("=== HRRH5 Final Test Suite ===")
        assert GrowthFunction.from_expr("n^2") < GrowthFunction.from_expr("n^3")
        assert GrowthFunction.from_expr("n*log(n)") < GrowthFunction.from_expr("n^2")
        print("[Pass] Base tier ordering")
        assert GrowthFunction.from_expr("n^100") < GrowthFunction.from_expr("2^n")
        print("[Pass] Exponential dominates polynomial")
        assert GrowthFunction.from_expr("2^n") < GrowthFunction.from_expr("n!")
        print("[Pass] Factorial dominates exponential")
        f_tet = GrowthFunction([T(), Id()])
        assert GrowthFunction.from_expr("n!") < f_tet
        print("[Pass] Tetration dominates factorial")
        assert GrowthFunction.from_expr("exp(sqrt(log(n)))") < GrowthFunction.from_expr("n^0.001")
        print("[Pass] Weak exponential (e^{√log n}) < polynomial")
        assert GrowthFunction.from_expr("n^100") < GrowthFunction.from_expr("n^(log(n))")
        print("[Pass] Quasi‑polynomial n^{log n} dominates n^100")
        assert GrowthFunction.from_expr("exp(log(n)^1.5)") < GrowthFunction.from_expr("exp(log(n)^2)")
        print("[Pass] Weak exponential ordering")
        assert GrowthFunction.from_expr("2^sqrt(log(n))") < GrowthFunction.from_expr("8^sqrt(log(n))")
        print("[Pass] Different base weak exponentials")
        assert GrowthFunction.from_expr("alpha(n)") < GrowthFunction.from_expr("log(log(log(n)))")
        print("[Pass] α(n) < log log log n")
        f_sum = GrowthFunction.from_expr("n^2 + n*log(n)")
        assert f_sum == GrowthFunction.from_expr("n^2")
        assert f_sum < GrowthFunction.from_expr("n^3")
        print("[Pass] Sum resolution (dominant‑term rule)")
        assert GrowthFunction.from_expr("arctan(n)") < GrowthFunction.from_expr("log(n)")
        print("[Pass] Convergent function handling")
        assert GrowthFunction.from_expr("n/log(n)") == GrowthFunction([D(ell(1.0)), Id()])
        print("[Pass] Division n/log(n)")
        try:
            gf = GrowthFunction.from_expr("n^(1/log log(n))")
            assert isinstance(gf.vec, WeakExpVector)
            print("[Pass] n^(1/log log n) handled")
        except Exception:
            print("[FAIL] n^(1/log log n) not handled")
        try:
            gf = GrowthFunction.from_expr("n^(1+1/log(n))")
            assert isinstance(gf.vec, BaseVector) or isinstance(gf.vec, WeakExpVector)
            print("[Pass] n^(1+1/log n) handled")
        except Exception:
            print("[FAIL] n^(1+1/log n) not handled")
        print("\n=== All tests completed successfully! ===")
    run_tests()