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
end

variable (ρ : Fin 2 → ℝ)

theorem ADD : evalR (shifted x y) ρ = some (ρ 0 + ρ 1) :=
  shifted_ok (strictVal_evalR ρ) (evalR_var 0) (evalR_var 1)
theorem MUL : evalR (prod x y) ρ = some (ρ 0 * ρ 1) :=
  prod_ok (strictVal_evalR ρ) (evalR_var 0) (evalR_var 1)
theorem BUMP : evalR (bump x) ρ = some (exp 1 / (exp (ρ 0) - ρ 0)) :=
  bump_ok (strictVal_evalR ρ) (evalR_var 0)
theorem SIGMOID : evalR (sig x) ρ = some (1 / (1 + exp (-(ρ 0)))) :=
  sig_ok (strictVal_evalR ρ) (evalR_var 0)
theorem TANH : evalR (hyperbolic x) ρ = some (Real.tanh (ρ 0)) :=
  hyperbolic_ok (strictVal_evalR ρ) (evalR_var 0)
theorem SILU : evalR (prod x (sig x)) ρ = some (ρ 0 * (1 / (1 + exp (-(ρ 0))))) :=
  prod_ok (strictVal_evalR ρ) (evalR_var 0)
    (sig_ok (strictVal_evalR ρ) (evalR_var 0))

end EmlNet
