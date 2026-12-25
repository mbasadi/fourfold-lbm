import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic

/-! Algebra behind the finite-size theory of the fourfold deformation (expansion in the lattice anisotropy). -/

namespace FiniteSize
open Real Finset

/-! ### 1. Harmonics of the link sums -/

/-- A lattice turned by 45 degrees multiplies the harmonic `4n` of a sum over four links by `(-1)^n`. -/
theorem turn45 (n : ℕ) (θ : ℝ) :
    ∑ j ∈ range 4, cos (4 * n * (j * (π / 2) + π / 4 - θ)) = (-1) ^ n * ∑ j ∈ range 4, cos (4 * n * (j * (π / 2) - θ)) := by
  rw [mul_sum]
  refine sum_congr rfl fun j _ => ?_
  have h : 4 * (n : ℝ) * (j * (π / 2) + π / 4 - θ) = 4 * n * (j * (π / 2) - θ) + n * π := by ring
  rw [h, cos_add_nat_mul_pi]

/-- The harmonics 1, 2, 3 of a sum over four links a quarter turn apart vanish. -/
theorem harmonics123 (θ : ℝ) :
    ∑ j ∈ range 4, cos (1 * (j * (π / 2) - θ)) = 0 ∧ ∑ j ∈ range 4, cos (2 * (j * (π / 2) - θ)) = 0 ∧
    ∑ j ∈ range 4, cos (3 * (j * (π / 2) - θ)) = 0 := by
  have a1 : cos (π / 2) = 0 := cos_pi_div_two
  have a2 : sin (π / 2) = 1 := sin_pi_div_two
  have key : ∀ x : ℝ, cos (x + π / 2) = - sin x ∧ sin (x + π / 2) = cos x := fun x => ⟨cos_add_pi_div_two x, sin_add_pi_div_two x⟩
  refine ⟨?_, ?_, ?_⟩ <;> simp only [sum_range_succ, sum_range_zero, Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat, zero_add]
  · have e1 : (1:ℝ) * (1 * (π / 2) - θ) = -θ + π / 2 := by ring
    have e2 : (1:ℝ) * (2 * (π / 2) - θ) = -θ + π := by ring
    have e3 : (1:ℝ) * (3 * (π / 2) - θ) = (-θ + π / 2) + π := by ring
    have e0 : (1:ℝ) * (0 * (π / 2) - θ) = -θ := by ring
    rw [e0, e1, e2, e3, cos_add_pi, cos_add_pi]; ring
  · have e0 : (2:ℝ) * (0 * (π / 2) - θ) = -2 * θ := by ring
    have e1 : (2:ℝ) * (1 * (π / 2) - θ) = -2 * θ + π := by ring
    have e2 : (2:ℝ) * (2 * (π / 2) - θ) = -2 * θ + 2 * π := by ring
    have e3 : (2:ℝ) * (3 * (π / 2) - θ) = (-2 * θ + π) + 2 * π := by ring
    rw [e0, e1, e2, e3, cos_add_two_pi, cos_add_two_pi, cos_add_pi]; ring
  · have e0 : (3:ℝ) * (0 * (π / 2) - θ) = -3 * θ := by ring
    have e1 : (3:ℝ) * (1 * (π / 2) - θ) = (-3 * θ + π / 2) + π := by ring
    have e2 : (3:ℝ) * (2 * (π / 2) - θ) = (-3 * θ + π) + 2 * π := by ring
    have e3 : (3:ℝ) * (3 * (π / 2) - θ) = (-3 * θ + π / 2) + 2 * π + 2 * π := by ring
    rw [e0, e1, e2, e3, cos_add_two_pi, cos_add_two_pi, cos_add_two_pi, cos_add_pi, cos_add_pi]; ring

/-- Sixth moment of the D2Q9 weights: isotropic part and the fourfold part `-(1/12) k² Re (kx + i ky)⁴`. -/
theorem sixth_moment (x y : ℝ) :
    1/9 * (x^6 + (-x)^6 + y^6 + (-y)^6) + 1/36 * ((x+y)^6 + (-x-y)^6 + (x-y)^6 + (-x+y)^6)
      = 5/12 * (x^2+y^2)^3 - 1/12 * (x^2+y^2) * (x^4 - 6*x^2*y^2 + y^4) := by ring

/-- An odd amplitude has no quadratic term in the anisotropy. -/
theorem odd_no_quadratic (a : ℝ → ℝ) (h : ∀ x, a (-x) = - a x) : iteratedDeriv 2 a 0 = 0 := by
  have h1 := iteratedDeriv_comp_neg 2 a 0
  have h2 : (fun x => a (-x)) = fun x => - a x := funext h
  rw [h2] at h1
  have h3 : iteratedDeriv 2 (fun x => - a x) 0 = - iteratedDeriv 2 a 0 := by
    simp
  rw [h3] at h1
  simp at h1
  linarith

/-! ### 2. The fourfold harmonic on a radial function -/

/-- `L g = g'/r`. -/
noncomputable def L (g : ℝ → ℝ) : ℝ → ℝ := fun r => deriv g r / r

theorem hobson4 (f f1 f2 f3 f4 : ℝ → ℝ) (h1 : ∀ r, HasDerivAt f (f1 r) r) (h2 : ∀ r, HasDerivAt f1 (f2 r) r)
    (h3 : ∀ r, HasDerivAt f2 (f3 r) r) (h4 : ∀ r, HasDerivAt f3 (f4 r) r) {r : ℝ} (hr : 0 < r) :
    r^4 * L (L (L (L f))) r = f4 r - 6 / r * f3 r + 15 / r^2 * f2 r - 15 / r^3 * f1 r := by
  have e1 : L f = fun x => f1 x / x := funext fun x => by simp [L, (h1 x).deriv]
  have d2 : ∀ x > 0, L (L f) x = f2 x / x^2 - f1 x / x^3 := fun x hx => by
    have hx' : x ≠ 0 := hx.ne'
    have := ((h2 x).div (hasDerivAt_id x) hx').deriv
    rw [e1]; simp only [L]
    have e : (fun x => f1 x / x) = f1 / id := rfl
    rw [e, this]; simp only [id]; field_simp
  have d3 : ∀ x > 0, L (L (L f)) x = f3 x / x^3 - 3 * f2 x / x^4 + 3 * f1 x / x^5 := fun x hx => by
    have hx' : x ≠ 0 := hx.ne'
    have ev : L (L f) =ᶠ[nhds x] fun y => f2 y / y^2 - f1 y / y^3 := by
      filter_upwards [lt_mem_nhds hx] with y hy using d2 y hy
    have hd : HasDerivAt (fun y => f2 y / y^2 - f1 y / y^3) ((f3 x * x^2 - f2 x * (2 * x)) / (x^2)^2 - (f2 x * x^3 - f1 x * (3 * x^2)) / (x^3)^2) x := by
      have p2 : HasDerivAt (fun y : ℝ => y^2) (2 * x) x := by simpa using hasDerivAt_pow 2 x
      have p3 : HasDerivAt (fun y : ℝ => y^3) (3 * x^2) x := by simpa using hasDerivAt_pow 3 x
      exact ((h3 x).fun_div p2 (by positivity)).fun_sub ((h2 x).fun_div p3 (by positivity))
    change deriv (L (L f)) x / x = _
    rw [ev.deriv_eq, hd.deriv]; field_simp; ring
  have ev : L (L (L f)) =ᶠ[nhds r] fun y => f3 y / y^3 - 3 * f2 y / y^4 + 3 * f1 y / y^5 := by
    filter_upwards [lt_mem_nhds hr] with y hy using d3 y hy
  have hr' : r ≠ 0 := hr.ne'
  have hd : HasDerivAt (fun y => f3 y / y^3 - 3 * f2 y / y^4 + 3 * f1 y / y^5)
      ((f4 r * r^3 - f3 r * (3 * r^2)) / (r^3)^2 - (3 * f3 r * r^4 - 3 * f2 r * (4 * r^3)) / (r^4)^2
        + (3 * f2 r * r^5 - 3 * f1 r * (5 * r^4)) / (r^5)^2) r := by
    have p3 : HasDerivAt (fun y : ℝ => y^3) (3 * r^2) r := by simpa using hasDerivAt_pow 3 r
    have p4 : HasDerivAt (fun y : ℝ => y^4) (4 * r^3) r := by simpa using hasDerivAt_pow 4 r
    have p5 : HasDerivAt (fun y : ℝ => y^5) (5 * r^4) r := by simpa using hasDerivAt_pow 5 r
    exact (((h4 r).fun_div p3 (by positivity)).fun_sub (((h3 r).const_mul 3).fun_div p4 (by positivity))).fun_add
      (((h2 r).const_mul 3).fun_div p5 (by positivity))
  change r^4 * (deriv (L (L (L f))) r / r) = _
  rw [ev.deriv_eq, hd.deriv]; field_simp; ring

/-! ### 3. The interface layer -/

/-- Radial and tangential momentum balance of the fourfold part, `(rN)' = T - 4X` and `(r²X)' = 4rT`: the hoop stress drops out of `4rN - rX`. -/
theorem layer_identity (N X T : ℝ → ℝ) (N' X' r : ℝ) (hr : r ≠ 0) (hN : HasDerivAt N N' r) (hX : HasDerivAt X X' r)
    (h1 : N r + r * N' = T r - 4 * X r) (h2 : 2 * r * X r + r^2 * X' = 4 * r * T r) :
    HasDerivAt (fun y => 4 * (y * N y) - y * X y) (-15 * X r) r := by
  have a := (((hasDerivAt_id r).fun_mul hN).const_mul 4).fun_sub ((hasDerivAt_id r).fun_mul hX)
  refine a.congr_deriv ?_
  simp only [id]
  have h3 : 2 * X r + r * X' = 4 * T r := by
    have : r * (2 * X r + r * X') = r * (4 * T r) := by linear_combination h2
    exact mul_left_cancel₀ hr this
  linear_combination 4 * h1 - h3

/-- Shape condition. `mp = m_l + m_v`, `tp = ρ_l t_l + ρ_v t_v`; jumps `RN`, `RX` of the outer Stokes flow; `IX`, `IT`, `IZ`: excess integrals of `X`, `T`, and `z T`;
`IZ = a R σ + Z`. The velocities `tp` and the tension `IT` drop out. -/
theorem shape_law (ν σ R a Z mp tp RN RX IX IT IZ : ℝ) (hR : R ≠ 0) (hσ : σ ≠ 0)
    (o1 : RN = -2 * ν * (4 * mp + tp)) (o2 : RX = -2 * ν * (mp + 4 * tp))
    (l1 : RN = IT - 4 * IX) (l2 : RX = 4 * IT - IX) (l3 : IX = -(4 / R) * IZ) (hZ : IZ = a * R * σ + Z) :
    a = -ν * mp / (2 * σ) - Z / (σ * R) := by
  have h : 60 * IZ = -30 * ν * mp * R := by
    have e : 4 * RN - RX = -15 * IX := by rw [l1, l2]; ring
    rw [o1, o2, l3] at e; field_simp at e; linear_combination -e
  rw [hZ] at h; field_simp; linear_combination h / 30

/-- The displacement `ψ₀'` of the round drop is almost a zero mode of the fourfold problem: only terms in `1/r` remain.
`e1` is the derivative of the radial balance `P = p(ψ) + (G/12) ψ (ψ'' + ψ'/r)` with `P' = (G/18) ψ'²/r`; `ψ1, ψ2, ψ3` are the derivatives of `ψ`. -/
theorem near_zero_mode (G ψ ψ1 ψ2 ψ3 p' r : ℝ) (hψ : ψ ≠ 0) (hr : r ≠ 0)
    (e1 : G / 18 * ψ1^2 / r = p' * ψ1 + G / 12 * (ψ1 * (ψ2 + ψ1 / r) + ψ * (ψ3 + ψ2 / r - ψ1 / r^2))) :
    p' * ψ1 / ψ + G / 12 * (ψ1 * (ψ2 + ψ1 / r) / ψ + (ψ3 + ψ2 / r - 16 * ψ1 / r^2))
      = -(15 * G / 12) * ψ1 / r^2 + G / 18 * ψ1^2 / (r * ψ) := by
  field_simp at e1 ⊢
  linear_combination -e1

end FiniteSize

#print axioms FiniteSize.turn45
#print axioms FiniteSize.harmonics123
#print axioms FiniteSize.sixth_moment
#print axioms FiniteSize.odd_no_quadratic
#print axioms FiniteSize.hobson4
#print axioms FiniteSize.layer_identity
#print axioms FiniteSize.shape_law
#print axioms FiniteSize.near_zero_mode
