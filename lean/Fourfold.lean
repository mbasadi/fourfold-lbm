import Mathlib

/-!
Exact lattice facts behind the fourfold deformation of Shan–Chen cylinders.

1. D3Q19 summed over the axis direction is D2Q9 (weights), so a field that does not
   vary along a lattice axis evolves as a D2Q9 field.
2. The D2Q9 weights are isotropic through fourth order and not at sixth order.
3. For an interface normal to a lattice axis, the rest state of the BGK scheme with Guo
   forcing at tau = 1 is steady if and only if a link condition holds, and with the
   Shan–Chen force that condition says the discrete normal pressure is the same at all nodes.
-/

namespace Fourfold

/-- (x, y, weight) of D2Q9. -/
def d2q9 : List (ℤ × ℤ × ℚ) :=
  [(0,0,4/9),(1,0,1/9),(-1,0,1/9),(0,1,1/9),(0,-1,1/9),
   (1,1,1/36),(-1,-1,1/36),(1,-1,1/36),(-1,1,1/36)]

/-- (x, y, z, weight) of D3Q19. -/
def d3q19 : List (ℤ × ℤ × ℤ × ℚ) :=
  [(0,0,0,1/3),
   (1,0,0,1/18),(-1,0,0,1/18),(0,1,0,1/18),(0,-1,0,1/18),(0,0,1,1/18),(0,0,-1,1/18),
   (1,1,0,1/36),(-1,-1,0,1/36),(1,-1,0,1/36),(-1,1,0,1/36),
   (1,0,1,1/36),(-1,0,-1,1/36),(1,0,-1,1/36),(-1,0,1,1/36),
   (0,1,1,1/36),(0,-1,-1,1/36),(0,1,-1,1/36),(0,-1,1,1/36)]

/-- Weight of D3Q19 collected on the in-plane velocity (x, y). -/
def projWeight (x y : ℤ) : ℚ :=
  ((d3q19.filter fun v => v.1 = x ∧ v.2.1 = y).map fun v => v.2.2.2).sum

/-- Summing D3Q19 over the third component gives the D2Q9 weights. -/
theorem d3q19_projects_to_d2q9 :
    ∀ v ∈ d2q9, projWeight v.1 v.2.1 = v.2.2 := by
  intro v hv
  simp only [d2q9, List.mem_cons, List.mem_nil_iff, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    norm_num [projWeight, d3q19, List.filter]

/-- Moment `Σ w x^a y^b` of D2Q9. -/
def mom (a b : ℕ) : ℚ := (d2q9.map fun v => v.2.2 * (v.1 : ℚ) ^ a * (v.2.1 : ℚ) ^ b).sum

theorem mom_zero : mom 0 0 = 1 := by norm_num [mom, d2q9]
theorem mom_two : mom 2 0 = 1/3 ∧ mom 1 1 = 0 := by constructor <;> norm_num [mom, d2q9]
/-- Fourth order is isotropic: `⟨x⁴⟩ = 3⟨x²y²⟩`. -/
theorem mom_four_isotropic : mom 4 0 = 1/3 ∧ mom 2 2 = 1/9 ∧ mom 4 0 = 3 * mom 2 2 := by
  refine ⟨?_, ?_, ?_⟩ <;> norm_num [mom, d2q9]
/-- Sixth order is not: isotropy needs `⟨x⁶⟩ = 5⟨x⁴y²⟩`, the lattice has `1/3` against `5/9`. -/
theorem mom_six_anisotropic : mom 6 0 = 1/3 ∧ mom 4 2 = 1/9 ∧ mom 6 0 ≠ 5 * mom 4 2 := by
  refine ⟨?_, ?_, ?_⟩ <;> norm_num [mom, d2q9]

/-! ### Interface normal to a lattice axis

Projected on the normal, the scheme is D1Q3 with weights 2/3, 1/6, 1/6. At rest and
tau = 1 the post-collision populations at node `n` are
`2ρ/3`, `ρ/6 + F/4` (moving up) and `ρ/6 - F/4` (moving down). -/

noncomputable section

variable (ρ F ψ : ℤ → ℝ) (G : ℝ)

/-- Density after one step from the rest state. -/
def rhoNew (n : ℤ) : ℝ :=
  2/3 * ρ n + (ρ (n-1) / 6 + F (n-1) / 4) + (ρ (n+1) / 6 - F (n+1) / 4)

/-- Bare momentum after one step from the rest state. -/
def momNew (n : ℤ) : ℝ :=
  (ρ (n-1) / 6 + F (n-1) / 4) - (ρ (n+1) / 6 - F (n+1) / 4)

/-- Link defect: `c_s² (ρ_{n+1} - ρ_n) - (F_n + F_{n+1})/2`. -/
def link (n : ℤ) : ℝ := (ρ (n+1) - ρ n) / 3 - (F n + F (n+1)) / 2

/-- The rest state is steady (density unchanged, Guo velocity zero) at every node
iff the link condition holds on every link. -/
theorem rest_steady_iff_link :
    (∀ n, rhoNew ρ F n = ρ n ∧ momNew ρ F n + F n / 2 = 0) ↔ ∀ n, link ρ F n = 0 := by
  constructor
  · intro h n
    obtain ⟨h1, h2⟩ := h n
    simp only [rhoNew, momNew] at h1 h2
    simp only [link]
    linarith
  · intro h n
    have h0 := h n
    have h1 := h (n-1)
    simp only [link, sub_add_cancel] at h0 h1
    constructor
    · simp only [rhoNew]; linarith
    · simp only [momNew]; linarith

/-- Shan–Chen force on the projected lattice. -/
def scForce (n : ℤ) : ℝ := -G * ψ n * (ψ (n+1) - ψ (n-1)) / 6

/-- Discrete normal pressure (Shan's tensor). -/
def pN (n : ℤ) : ℝ := ρ n / 3 + G / 12 * ψ n * (ψ (n+1) + ψ (n-1))

/-- With the Shan–Chen force the link defect is the jump of the discrete normal pressure. -/
theorem link_eq_pressure_jump (n : ℤ) :
    link ρ (scForce ψ G) n = pN ρ ψ G (n+1) - pN ρ ψ G n := by
  simp only [link, scForce, pN, add_sub_cancel_right]
  ring_nf

/-- A flat interface normal to a lattice axis is at rest iff the discrete normal pressure
is the same at all nodes: a three-term recurrence for `ψ` at a given pressure. -/
theorem rest_steady_iff_pressure_const :
    (∀ n, rhoNew ρ (scForce ψ G) n = ρ n ∧
        momNew ρ (scForce ψ G) n + scForce ψ G n / 2 = 0) ↔
      ∀ n, pN ρ ψ G (n+1) = pN ρ ψ G n := by
  rw [rest_steady_iff_link]
  constructor
  · intro h n; have := h n; rw [link_eq_pressure_jump] at this; linarith
  · intro h n; rw [link_eq_pressure_jump]; linarith [h n]

end

end Fourfold
