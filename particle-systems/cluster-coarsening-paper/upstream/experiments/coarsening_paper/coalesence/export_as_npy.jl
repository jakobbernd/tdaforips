using AggDiff
using Parameters
using Distances
using Plots
using JLD2
import SciMLBase: strip_solution
using NPZ
using StatsBase    # Für das Monte-Carlo-Sampling
using Random       # Für den Jitter (Zufallsrauschen)

# ==========================================
# 1. PARAMETER & PROBLEM SETUP
# ==========================================
p = Params(method=:SG, tmax=1.0, N=2^8, κ=1, dt0=2^(-14), ftol_stationary=1e-10)
@unpack N = p

a = 0.1
b = 0.9
ρ0 = zeros(N)
ρ0[round(Int, N * a):round(Int, N * b)] .= 1.0

ℓ::Float64 = 0.08
γ::Float64 = 2000
W(x) = W_HK(x, γ, ℓ)
∇W(x) = ∇W_HK(x, γ, ℓ)

path = Base.@__DIR__
prob = Problem(p, ρ0, W; normalizeW=false)

# ==========================================
# 2. PARTIKEL SIMULATION
# ==========================================
println("--- Starte Partikel-Simulation ---")
J = 50 # Anzahl Partikel
u₀ = collect(range(0.0, 1.0 - 1 / J, length=J)) # Startpositionen
tmax_part = 0.05 
sol_part = simulate_particles(∇W, J, noise=true, tmax=tmax_part, u₀=u₀; dt=0.00005)

# Koordinaten auf den Kreis in R2 mappen
pos_1d_part = Array(sol_part)'
theta_part = pos_1d_part .* (2 * π)
x_part = cos.(theta_part)
y_part = sin.(theta_part)

# In Numpy-Array umwandeln und exportieren
moving_point_cloud_part = cat(x_part, y_part, dims=3)
npzwrite("moving_point_cloud_particles.npy", moving_point_cloud_part)
println("Erfolgreich exportiert! Shape Partikel-Array: ", size(moving_point_cloud_part))


# ==========================================
# 3. PDE SIMULATION & POINT CLOUD SAMPLING
# ==========================================
println("\n--- Starte PDE-Simulation ---")
sol_pde = compute_solution(prob; path=path)

# Extrahiere die Dichtematrix: Form (Gitterzellen N, Zeitschritte)
ρdata = sol_pde.ρdata 
tsteps = sol_pde.tsteps

# Sampling Parameter
N_points = J         # J (50) Partikel samplen
dx = 1.0 / N         # Breite einer einzelnen Gitterzelle auf dem Intervall [0,1]
pde_pos_1d = zeros(tsteps, N_points)

println("Generiere Point Cloud aus der PDE-Dichte...")
for t in 1:tsteps
    ρ_t = ρdata[:, t]
    
    # Normierung (fängt minimale numerische Ungenauigkeiten ab)
    ρ_norm = max.(ρ_t, 0.0)
    ρ_norm ./= sum(ρ_norm)
    
    # Ziehe N_points aus den N Gitterzellen basierend auf der Dichte
    sampled_indices = sample(1:N, Weights(ρ_norm), N_points, replace=true)
    
    # Umwandlung der Indizes in physikalische Koordinaten inkl. Jitter
    for p_idx in 1:N_points
        cell_idx = sampled_indices[p_idx]
        
        # (cell_idx - 1) * dx berechnet den linken Rand der Zelle.
        # rand() * dx setzt das Partikel zufällig irgendwo in diese Zelle.
        pde_pos_1d[t, p_idx] = (cell_idx - 1 + rand()) * dx
    end
end

# Koordinaten auf den Kreis in R2 mappen
theta_pde = pde_pos_1d .* (2 * π)
x_pde = cos.(theta_pde)
y_pde = sin.(theta_pde)

# In Numpy-Array umwandeln und exportieren
moving_point_cloud_pde = cat(x_pde, y_pde, dims=3)
npzwrite("moving_point_cloud_pde.npy", moving_point_cloud_pde)
println("Erfolgreich exportiert! Shape PDE-Array: ", size(moving_point_cloud_pde))