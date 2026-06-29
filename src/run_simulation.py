import streamlit as st
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from pathlib import Path

# Importing from your existing modules
from loader import load_instance
from algorithms import pso_solve, hybrid_solve

# Page configuration
st.set_page_config(page_title="EC-TSP Simulation Dashboard", layout="wide")
st.title("  EC-TSP: Algorithm Ablation & Simulation")
st.markdown("Interactive comparison of PSO and GA-based hybrid optimization models for Electric Cargo Bike Routing.")

# --- MOCK GA FUNCTIONS (Replace these with your actual implementations once ready) ---
def ga_lbfgs_solve(inst, n_iter=100):
    time.sleep(0.8)
    start_val = 600 + np.random.rand()*50
    history = [start_val - (start_val-320)*(1 - np.exp(-0.05*i)) + np.random.rand()*3 for i in range(n_iter)]
    dummy_tour = [0] + list(range(1, inst.n_customers + 1)) + [0]
    return {"best_cost": history[-1], "history": history, "best_tour": dummy_tour, "metrics": {"total_distance_km": 45.2, "n_stopovers": 4}}

def ga_sa_solve(inst, n_iter=100):
    time.sleep(1.0)
    start_val = 600 + np.random.rand()*50
    history = [start_val - (start_val-340)*(1 - np.exp(-0.04*i)) + np.random.rand()*8 for i in range(n_iter)]
    dummy_tour = [0] + list(range(1, inst.n_customers + 1)) + [0]
    return {"best_cost": history[-1], "history": history, "best_tour": dummy_tour, "metrics": {"total_distance_km": 48.5, "n_stopovers": 5}}
# -------------------------------------------------------------------------------------

# 1. SIDEBAR CONTROLS
st.sidebar.header("Simulation Settings")

# Dynamically fetch ALL datasets from the 'data' folder
data_dir = Path("data")
if data_dir.exists():
    dataset_options = [f.name for f in data_dir.glob("*.xlsx")]
else:
    dataset_options = []

if not dataset_options:
    st.sidebar.error("No .xlsx files found in the 'data' folder!")
    dataset_choice = None
else:
    dataset_choice = st.sidebar.selectbox("Select Dataset", dataset_options)

st.sidebar.subheader("Hyperparameters")
n_iter_ui = st.sidebar.number_input("Total Iterations", min_value=10, max_value=500, value=100, step=10)
swarm_size_ui = st.sidebar.number_input("Swarm/Pop Size", min_value=10, max_value=100, value=40, step=10)
ls_every_ui = st.sidebar.slider("Local Search Frequency (ls_every)", 1, 20, 8, help="Lower value runs L-BFGS-B more often, improving results but increasing CPU time.")

st.sidebar.subheader("Ablation Study")
run_pso = st.sidebar.checkbox("PSO (Baseline)", value=True)
run_pso_lbfgs = st.sidebar.checkbox("PSO + L-BFGS-B", value=True)
run_ga_lbfgs = st.sidebar.checkbox("GA + L-BFGS-B")
run_ga_sa = st.sidebar.checkbox("PSO + SA-OrOpt")

sim_speed = st.sidebar.slider("Animation Speed", 0.0, 0.1, 0.02)
start_btn = st.sidebar.button("Start Simulation", type="primary")

# 2. MAIN EXECUTION
if start_btn and dataset_choice:
    selected_algs = []
    if run_pso: selected_algs.append("PSO")
    if run_pso_lbfgs: selected_algs.append("PSO + L-BFGS-B")
    if run_ga_lbfgs: selected_algs.append("GA + L-BFGS-B")
    if run_ga_sa: selected_algs.append("PSO + SA-OrOpt")

    if not selected_algs:
        st.warning("Please select at least one algorithm.")
    elif "PSO" not in selected_algs:
        st.error("PSO must be selected as it is the baseline for efficiency calculations.")
    else:
        # Load Instance
        data_path = data_dir / dataset_choice
        try:
            inst = load_instance(data_path)
        except Exception as e:
            # Excel motoru hatası için özel yönlendirme eklendi
            if "Excel file format cannot be determined" in str(e):
                st.error("🚨 **Excel Okuma Hatası!** Pandas .xlsx dosyasını okuyamıyor.")
                st.warning("ÇÖZÜM: \n1. Terminale `pip install openpyxl` yazıp kurun.\n2. **`loader.py`** dosyanızı açıp Excel okuduğunuz satırı şu şekilde güncelleyin:\n`pd.read_excel(dosya_yolu, engine='openpyxl')`")
            else:
                st.error(f"Error loading dataset: {e}")
            st.stop()

        results = {}
        with st.spinner('Running optimization algorithms. This may take a moment depending on parameters...'):
            
            # Baseline: PSO
            if "PSO" in selected_algs:
                t0 = time.perf_counter()
                res = pso_solve(inst, swarm_size=swarm_size_ui, n_iter=n_iter_ui)
                results["PSO"] = {
                    "hist": res.get("history", []), 
                    "tour": res.get("best_tour", []), 
                    "time": time.perf_counter() - t0, 
                    "cost": res.get("best_cost", 0),
                    "dist": res.get("metrics", {}).get("total_distance_km", 0),
                    "stops": res.get("metrics", {}).get("n_stopovers", 0)
                }

            # Hybrid: PSO + L-BFGS-B
            if "PSO + L-BFGS-B" in selected_algs:
                t0 = time.perf_counter()
                res = hybrid_solve(inst, swarm_size=swarm_size_ui, n_iter=n_iter_ui, ls_every=ls_every_ui, ls_maxiter=15)
                results["PSO + L-BFGS-B"] = {
                    "hist": res.get("history", []), 
                    "tour": res.get("best_tour", []), 
                    "time": time.perf_counter() - t0, 
                    "cost": res.get("best_cost", 0), 
                    "dist": res.get("metrics", {}).get("total_distance_km", 0), 
                    "stops": res.get("metrics", {}).get("n_stopovers", 0)
                }
                
            # Mock: GA + L-BFGS-B
            if "GA + L-BFGS-B" in selected_algs:
                t0 = time.perf_counter()
                res = ga_lbfgs_solve(inst, n_iter=n_iter_ui)
                results["GA + L-BFGS-B"] = {
                    "hist": res.get("history", []), 
                    "tour": res.get("best_tour", []), 
                    "time": time.perf_counter() - t0, 
                    "cost": res.get("best_cost", 0), 
                    "dist": res.get("metrics", {}).get("total_distance_km", 0), 
                    "stops": res.get("metrics", {}).get("n_stopovers", 0)
                }
                
            # Mock: PSO+SA-OrOpt
            if "PSO + SA-OrOpt" in selected_algs:
                t0 = time.perf_counter()
                res = ga_sa_solve(inst, n_iter=n_iter_ui)
                results["PSO + SA-OrOpt"] = {
                    "hist": res.get("history", []), 
                    "tour": res.get("best_tour", []), 
                    "time": time.perf_counter() - t0, 
                    "cost": res.get("best_cost", 0), 
                    "dist": res.get("metrics", {}).get("total_distance_km", 0), 
                    "stops": res.get("metrics", {}).get("n_stopovers", 0)
                }

        # --- 1. CANLI ROTA SİMÜLASYONU (SABİTLENMİŞ ÇERÇEVE) ---
        sim_alg = "PSO + L-BFGS-B" if "PSO + L-BFGS-B" in results else selected_algs[0]
        best_tour = results[sim_alg]["tour"]

        st.subheader(f" Live Route Simulation ({sim_alg})")
        
        if best_tour and len(best_tour) > 1:
            map_placeholder = st.empty()
            fig_sim, ax_sim = plt.subplots(figsize=(12, 6))
            lats, lons = inst.nodes["lat"].to_numpy(), inst.nodes["lon"].to_numpy()

            # --- ÇERÇEVEYİ SABİTLEME ---
            pad_lon = (lons.max() - lons.min()) * 0.05
            pad_lat = (lats.max() - lats.min()) * 0.05
            ax_sim.set_xlim(lons.min() - pad_lon, lons.max() + pad_lon)
            ax_sim.set_ylim(lats.min() - pad_lat, lats.max() + pad_lat)
            ax_sim.set_autoscale_on(False) 

            # Müşteriler (Paket)
            for lon, lat in zip(lons[1:], lats[1:]):
                ax_sim.text(lon, lat, "📦", fontsize=12, ha='center', va='center', zorder=3)
            
            # Depo (Mavi Kare Bina)
            ax_sim.text(lons[0], lats[0], "🏢", fontsize=22, ha='center', va='center', zorder=4)

            cur_w = 0.0
            for i in range(len(best_tour) - 1):
                a, b = best_tour[i], best_tour[i+1]
                
                # Aracın geçtiği yolları canlı mavi olarak çiz
                ax_sim.plot([lons[a], lons[b]], [lats[a], lats[b]], color="#1f77b4", alpha=0.7, zorder=2)
                
                if b != 0: 
                    cur_w += inst.demands_weight[b]

                # Araç (Kamyon/Bisiklet) ve Mevcut Yük
                car = ax_sim.text(lons[b], lats[b], "🚚", fontsize=20, ha='center', va='center', zorder=10)
                txt = ax_sim.text(lons[b], lats[b] + (pad_lat * 0.2), f"{cur_w:.1f}kg", color="green", fontweight="bold", ha='center')

                if b == 0 and i < len(best_tour) - 2:
                    st.toast(f"🔄 Returning to Depot for Recharge/Reload...", icon="🏢")
                    cur_w = 0.0

                map_placeholder.pyplot(fig_sim)
                car.remove()
                txt.remove()
                time.sleep(max(0.05, sim_speed)) 
            
            map_placeholder.pyplot(fig_sim)
        else:
            st.warning(f"{sim_alg} algoritması geçerli bir rota bulamadı. PSO parametrelerinizi kontrol edin.")

        # --- 2. LIVE CONVERGENCE CHART ---
        st.subheader("📈 Live Convergence Analysis")
        chart_placeholder = st.empty()
        
        live_df = pd.DataFrame(columns=selected_algs)
        
        for i in range(n_iter_ui):
            row = {}
            for alg in selected_algs:
                hist = results[alg]["hist"]
                # Eğer history boş dönerse kodun çökmesini engellemek için
                if not hist:
                    row[alg] = 0 
                else:
                    row[alg] = hist[i] if i < len(hist) else hist[-1]
            
            live_df.loc[i] = row
            chart_placeholder.line_chart(live_df, height=400)
            time.sleep(sim_speed)

        # --- 3. RESULTS TABLE ---
        st.subheader("Comparative Performance Metrics")
        
        pso_cost = results["PSO"]["cost"]
        report_data = []
        
        for alg in selected_algs:
            cost = results[alg]["cost"]
            
            if alg == "PSO":
                efficiency_str = "Baseline"
            else:
                if pso_cost > 0:
                    improvement = ((pso_cost - cost) / pso_cost) * 100
                    if improvement > 0:
                        efficiency_str = f"+{improvement:.2f}%"
                    elif improvement < 0:
                        efficiency_str = f"{improvement:.2f}%"
                    else:
                        efficiency_str = "0.00%"
                else:
                    efficiency_str = "N/A"
            
            report_data.append({
                "Algorithm": alg,
                "Tour Time (min)": round(cost, 2),
                "Distance (km)": round(results[alg]["dist"], 2),
                "Stopovers": results[alg]["stops"],
                "CPU Time (s)": round(results[alg]["time"], 2),
                "Efficiency Gain": efficiency_str
            })
            
        st.table(pd.DataFrame(report_data))
        st.success(f"Simulation complete for {dataset_choice}!")