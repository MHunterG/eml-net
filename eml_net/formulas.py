"""Build pure postfix words. Only leaves 1, x, y and the binary E survive.

The identities below are over the reals. See README for the derivation
and the numerical limits of the literal evaluation.
"""


def E(a: str, b: str) -> str:
    return a + b + "E"


def X(a: str) -> str:
    return E(a, "1")


def D(a: str, b: str) -> str:
    """exp(a) - b."""
    return E(a, X(b))


def L(a: str) -> str:
    """log(a), a > 0."""
    return D("1", E("1", a))


def G(a: str) -> str:
    """exp(a) - a >= 1."""
    return D(a, a)


ZERO = D("1", X("1"))
LOG_E_MINUS_ONE = L(G("1"))


def neg(a: str) -> str:
    # 1 - (e - ((e - 1) - a)). Avoids subtracting exp(a) from G(a).
    return D(ZERO, D("1", D(LOG_E_MINUS_ONE, a)))


def add(a: str, b: str) -> str:
    return D(a, D(L(G(a)), b))


def shifted_add(a: str, b: str) -> str:
    # add(a-c, b+c), with c=exp(e)-1. This keeps exp(exp(a)-a-b)
    # representable for larger positive partial sums in a dot product.
    return add(D(ZERO, D(X("1"), a)), D(X("1"), D(ZERO, b)))


def mul(a: str, b: str) -> str:
    # Expand (exp(a) - G(a)) * (exp(b) - G(b)).
    # The four exponent arguments follow NEMS' real product decomposition.
    u, v = L(G(a)), L(G(b))
    p, q, r, s = add(a, b), add(a, v), add(u, v), add(b, u)
    return D(p, D(q, D(r, X(s))))


def sigmoid(a: str) -> str:
    return X(neg(L(D(neg(a), neg("1")))))


def tanh(a: str) -> str:
    p = sigmoid(shifted_add(a, a))
    return D(L(p), D(ZERO, p))


ADD = shifted_add("x", "y")
MUL = mul("x", "y")
SIGMOID = sigmoid("x")
TANH = tanh("x")
SILU = mul("x", SIGMOID)
# exp(1 - log(G(x))) = e / (exp(x) - x), in (0, e].
BUMP = X(E(ZERO, G("x")))

# These templates reproduce the two outcomes of the K <= 21 Digits searches.
# Registration is for conversion. The generator enumerates trees independently.
_SCALED = E(E("1", D(X("1"), "1")), G("x"))
AFFINE_BUMP = D("1", X(_SCALED))
NEG_AFFINE_BUMP = D(_SCALED, X("1"))
LOG_BUMP = E(E(ZERO, G("x")), D(X("1"), "x"))

# Selected by validation loss in the character transformer.
LOG_GAP = E("1", E(E("1", G("x")), E("1", G(X("1")))))
