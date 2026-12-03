using NPZ
using JLD2
using LinearAlgebra

# ==========================================
# Gitter-Parameter für die Cubical Homology
# ==========================================
grid_res = 100              # Auflösung des 2D-Gitters (z.B. 100x100 Pixel)
x_min, x_max = -1.5, 1.5    # Ränder des Gitters (Kreis hat Radius 1.0)
y_min, y_max = -1.5, 1.5

x_grid = range(x_min, x_max, length=grid_res)
y_grid = range(y_min, y_max, length=grid_res)

# ==========================================
# 1. ABM Partikelwolke -> 2D Dichtematrix
# ==========================================
println("Lade Partikel-Daten...")
# Form: (Zeitschritte, Partikelanzahl, 2)
abm_particles = npzread("moving_point_cloud_particles.npy")
tsteps_abm, J, _ = size(abm_particles)

# Parameter für die "indikatorartige Gaußkurve" (Kernel Density Estimation)
sigma_abm = 0.1  # Varianz/Breite der Partikel-Gaußglocke

abm_density_2d = zeros(tsteps_abm, grid_res, grid_res)

println("Berechne ABM-Dichte (Summe der Gauß-Kerne)...")
for t in 1:tsteps_abm
    for i in 1:grid_res
        for j in 1:grid_res
            xx = x_grid[i]
            yy = y_grid[j]
            
            # Summiere die Gauß-Kurven aller Partikel für den aktuellen Gitterpunkt
            val = 0.0
            for p in 1:J
                px = abm_particles[t, p, 1]
                py = abm_particles[t, p, 2]
                dist_sq = (xx - px)^2 + (yy - py)^2
                val += exp(-dist_sq / (2 * sigma_abm^2))
            end
            abm_density_2d[t, i, j] = val
        end
    end
end

npzwrite("density_abm_2d.npy", abm_density_2d)
println("-> ABM 2D-Dichte gespeichert! Shape: ", size(abm_density_2d))


# ==========================================
# 2. PDE 1D Lösung -> 2D Dichtematrix
# ==========================================
println("\nLade PDE-Daten...")
# Wir laden die Dichte direkt aus der gespeicherten JLD2-Datei der Methode :SG
@load "SG.jld2" ρdata N tsteps 

# Da die PDE auf dem 1D-Intervall [0,1] lebt, wir sie aber im Raum (R2)
# auf den Einheitskreis biegen, brauchen wir ein radikales Gaußprofil, 
# damit der Ring eine "Dicke" bekommt und im Gitter greifbar wird.
sigma_radial = 0.1 

pde_density_2d = zeros(tsteps, grid_res, grid_res)

println("Berechne PDE-Dichte auf dem 2D-Kreisring...")
for t in 1:tsteps
    ρ_t = ρdata[:, t]
    
    for i in 1:grid_res
        for j in 1:grid_res
            xx = x_grid[i]
            yy = y_grid[j]
            
            r = sqrt(xx^2 + yy^2)
            
            if r == 0.0
                pde_density_2d[t, i, j] = 0.0
                continue
            end
            
            # 1. Finde den Winkel theta im Bereich [0, 2π)
            theta = atan(yy, xx)
            if theta < 0
                theta += 2*pi
            end
            
            # 2. Mappe den Winkel auf den PDE-Array-Index (1 bis N)
            u = theta / (2*pi)
            idx = round(Int, u * N) + 1
            if idx > N; idx = 1; end # Periodische Randbedingung schließen
            
            # 3. Berechne Wert: 1D-Dichte * radiale Gauß-Glocke (Ringdicke)
            val = ρ_t[idx] * exp(-(r - 1.0)^2 / (2 * sigma_radial^2))
            pde_density_2d[t, i, j] = val
        end
    end
end

npzwrite("density_pde_2d.npy", pde_density_2d)
println("-> PDE 2D-Dichte gespeichert! Shape: ", size(pde_density_2d))