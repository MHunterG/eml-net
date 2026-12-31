import NemsReal

/- Scalar identities for the strict-real evaluator from the NEMS checkout.
   The check script appends claims tying these trees to the Python words. -/
namespace EmlNet
open Nems EML Term Real

def shifted (a b : T) : T :=
  Wadd1b (F1b const_0 (F1b const_e a)) (F1b const_e (F1b const_0 b))

def prod (a b : T) : T :=
  let u := B1b a
  let v := B1b b
  F1b (Wadd1b a b) (F1b (Wadd1b a v) (F1b (Wadd1b u v) (E (Wadd1b b u))))

def opposite (a : T) : T :=
  F1b const_0 (F1b one (F1b (B1b one) a))

def sig (a : T) := E (opposite (L (F1b (opposite a) (opposite one))))
def hyperbolic (a : T) :=
  let p := sig (shifted a a)
  F1b (L p) (F1b const_0 p)

def bump (a : T) := E (eml const_0 (F1b a a))

def scaledArg (a : T) := eml (eml one (F1b const_e one)) (F1b a a)
def affineBump (a : T) := F1b one (E (scaledArg a))
def negAffineBump (a : T) := F1b (scaledArg a) const_e
def logBump (a : T) := eml (eml const_0 (F1b a a)) (F1b const_e a)

def logGap (a : T) := eml one (eml (eml one (F1b a a))
    (eml one (F1b const_e const_e)))

noncomputable def inner := exp 1 - log (exp (exp 1) - exp 1)
noncomputable def offset := -log inner / exp (exp 1)

theorem inner_bounds : 0 < inner ∧ inner < 1 := by
  have he : 2 < exp 1 := by linarith [exp_one_gt_d9]
  have hp := exp_sub_self_pos (exp 1)
  unfold inner
  constructor
  · have hl := (log_lt_iff_lt_exp hp).2 (show exp (exp 1) - exp 1 < exp (exp 1) by linarith)
    linarith
  · have hl : exp (exp 1 - 1) < exp (exp 1) - exp 1 := by
      rw [exp_sub, div_lt_iff₀ (exp_pos 1)]
      have hs := Nems.R.shift_gt
      unfold Nems.R.shift at hs
      nlinarith
    linarith [(lt_log_iff_exp_lt hp).2 hl]

theorem offset_pos : 0 < offset :=
  div_pos (neg_pos.mpr (log_neg inner_bounds.1 inner_bounds.2)) (exp_pos _)

section
variable {V : T → ℝ → Prop} (h : StrictVal V) {a b : T} {u v : ℝ}
include h

theorem shifted_ok (ha : V a u) (hb : V b v) : V (shifted a b) (u+v) := by
  refine val_congr (val_Wadd1b h
    (val_F1b h (val_const_0 h) (val_F1b h (val_const_e h) ha))
    (val_F1b h (val_const_e h) (val_F1b h (val_const_0 h) hb))) ?_
  ring

theorem prod_ok (ha : V a u) (hb : V b v) : V (prod a b) (u*v) := by
  have l := val_B1b h ha
  have r := val_B1b h hb
  refine val_congr (val_F1b h (val_Wadd1b h ha hb)
    (val_F1b h (val_Wadd1b h ha r)
      (val_F1b h (val_Wadd1b h l r) (val_E h (val_Wadd1b h hb l))))) ?_
  simp only [exp_add, exp_log (exp_sub_self_pos _)]
  ring

theorem opposite_ok (ha : V a u) : V (opposite a) (-u) := by
  refine val_congr (val_F1b h (val_const_0 h)
    (val_F1b h h.one (val_F1b h (val_B1b h h.one) ha))) ?_
  rw [exp_zero, exp_log (exp_sub_self_pos _)]
  ring

theorem sig_ok (ha : V a u) : V (sig a) (1 / (1 + exp (-u))) := by
  have d := val_F1b h (opposite_ok h ha) (opposite_ok h h.one)
  have dp : 0 < exp (-u) - -1 := by linarith [exp_pos (-u)]
  refine val_congr (val_E h (opposite_ok h (val_L h d dp))) ?_
  rw [exp_neg, exp_log dp, sub_neg_eq_add, add_comm, one_div]

theorem hyperbolic_ok (ha : V a u) : V (hyperbolic a) (Real.tanh u) := by
  have s := sig_ok h (shifted_ok h ha ha)
  have sp : 0 < 1 / (1 + exp (-(u+u))) := by positivity
  refine val_congr (val_F1b h (val_L h s sp) (val_F1b h (val_const_0 h) s)) ?_
  rw [exp_log sp, exp_zero, Real.tanh_eq, exp_neg, exp_neg, exp_add]
  have H := exp_pos u
  field_simp
  ring

theorem bump_ok (ha : V a u) : V (bump a) (exp 1 / (exp u - u)) := by
  have pos := exp_sub_self_pos u
  refine val_congr (val_E h (h.eml (val_const_0 h) (val_F1b h ha ha) pos)) ?_
  rw [exp_zero, exp_sub, exp_log pos]

theorem scaled_ok (ha : V a u) :
    V (scaledArg a) (exp (exp 1 - log (exp (exp 1) - 1)) - log (exp u - u)) := by
  have hp : 0 < exp (exp 1) - 1 := sub_pos.mpr (one_lt_exp_iff.mpr (exp_pos 1))
  have hg := exp_sub_self_pos u
  have hc := h.eml h.one (val_F1b h (val_const_e h) h.one) hp
  exact h.eml hc (val_F1b h ha ha) hg

omit h in
theorem scaled_eq (u : ℝ) :
    exp (exp (exp 1 - log (exp (exp 1) - 1)) - log (exp u - u)) =
    exp (1 / (exp (exp 1) - 1)) * (exp 1 / (exp u - u)) := by
  have hp : 0 < exp (exp 1) - 1 := sub_pos.mpr (one_lt_exp_iff.mpr (exp_pos 1))
  have hg := exp_sub_self_pos u
  have eq : exp (exp 1) / (exp (exp 1) - 1) = 1 / (exp (exp 1) - 1) + 1 := by
    field_simp
    ring
  rw [exp_sub (exp 1) (log _), exp_log hp, exp_sub, exp_log hg, eq, exp_add, mul_div_assoc]

theorem affineBump_ok (ha : V a u) :
    V (affineBump a) (exp 1 - exp (1 / (exp (exp 1) - 1)) * (exp 1 / (exp u - u))) := by
  refine val_congr (val_F1b h h.one (val_E h (scaled_ok h ha))) ?_
  rw [scaled_eq u]

theorem negAffineBump_ok (ha : V a u) :
    V (negAffineBump a) (-(exp 1 - exp (1 / (exp (exp 1) - 1)) * (exp 1 / (exp u - u)))) := by
  refine val_congr (val_F1b h (scaled_ok h ha) (val_const_e h)) ?_
  rw [scaled_eq u, neg_sub]

theorem logBump_ok (ha : V a u) (hu : u < exp (exp 1)) :
    V (logBump a) (exp 1 / (exp u - u) - log (exp (exp 1) - u)) := by
  have hg := exp_sub_self_pos u
  refine val_congr (h.eml (h.eml (val_const_0 h) (val_F1b h ha ha) hg)
    (val_F1b h (val_const_e h) ha) (sub_pos.mpr hu)) ?_
  rw [exp_zero, exp_sub, exp_log hg]

theorem logGap_ok (ha : V a u) :
    V (logGap a) (-log (1 / (exp u - u) + offset)) := by
  have hg := exp_sub_self_pos u
  have hx := h.eml h.one (val_F1b h ha ha) hg
  have hc : V (eml one (F1b const_e const_e)) inner :=
    h.eml h.one (val_F1b h (val_const_e h) (val_const_e h)) (exp_sub_self_pos _)
  have ht := h.eml hx hc inner_bounds.1
  have eq : exp (exp 1 - log (exp u - u)) - log inner =
      exp (exp 1) * (1 / (exp u - u) + offset) := by
    rw [exp_sub, exp_log hg]
    unfold offset
    field_simp
    ring
  rw [eq] at ht
  have pos := add_pos (one_div_pos.mpr hg) offset_pos
  refine val_congr (h.eml h.one ht (mul_pos (exp_pos _) pos)) ?_
  rw [log_mul (exp_pos _).ne' pos.ne', log_exp]
  ring
end

variable (ρ : Fin 2 → ℝ)

theorem ADD : evalR (shifted x y) ρ = some (ρ 0 + ρ 1) :=
  shifted_ok (strictVal_evalR ρ) (evalR_var 0) (evalR_var 1)
theorem MUL : evalR (prod x y) ρ = some (ρ 0 * ρ 1) :=
  prod_ok (strictVal_evalR ρ) (evalR_var 0) (evalR_var 1)
theorem BUMP : evalR (bump x) ρ = some (exp 1 / (exp (ρ 0) - ρ 0)) :=
  bump_ok (strictVal_evalR ρ) (evalR_var 0)
theorem AFFINE_BUMP : evalR (affineBump x) ρ =
    some (exp 1 - exp (1 / (exp (exp 1) - 1)) * (exp 1 / (exp (ρ 0) - ρ 0))) :=
  affineBump_ok (strictVal_evalR ρ) (evalR_var 0)
theorem NEG_AFFINE_BUMP : evalR (negAffineBump x) ρ =
    some (-(exp 1 - exp (1 / (exp (exp 1) - 1)) * (exp 1 / (exp (ρ 0) - ρ 0)))) :=
  negAffineBump_ok (strictVal_evalR ρ) (evalR_var 0)
theorem LOG_BUMP (h : ρ 0 < exp (exp 1)) : evalR (logBump x) ρ =
    some (exp 1 / (exp (ρ 0) - ρ 0) - log (exp (exp 1) - ρ 0)) :=
  logBump_ok (strictVal_evalR ρ) (evalR_var 0) h
theorem LOG_GAP : evalR (logGap x) ρ =
    some (-log (1 / (exp (ρ 0) - ρ 0) + offset)) :=
  logGap_ok (strictVal_evalR ρ) (evalR_var 0)
theorem SIGMOID : evalR (sig x) ρ = some (1 / (1 + exp (-(ρ 0)))) :=
  sig_ok (strictVal_evalR ρ) (evalR_var 0)
theorem TANH : evalR (hyperbolic x) ρ = some (Real.tanh (ρ 0)) :=
  hyperbolic_ok (strictVal_evalR ρ) (evalR_var 0)
theorem SILU : evalR (prod x (sig x)) ρ = some (ρ 0 * (1 / (1 + exp (-(ρ 0))))) :=
  prod_ok (strictVal_evalR ρ) (evalR_var 0)
    (sig_ok (strictVal_evalR ρ) (evalR_var 0))

end EmlNet
