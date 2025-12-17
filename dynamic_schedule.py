import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pulp import LpMinimize, LpProblem, LpVariable, lpSum, LpBinary

# ===== 參數設定 =====
battery_capacity = 2000
max_power = 250
SOC_min_base = 0.1 * battery_capacity
SOC_max_base = 0.9 * battery_capacity
initial_soc = SOC_min_base
h = 1 / 60           #-------------------改15分鐘
penalty_per_kw = 223.6
interval_hour = h
interval_min = 15
signed_contract_capacity = 1175
max_ramp_dis = 50
max_ramp_charge = 50
# 你可以自由設定排程日期(yyyy-mm-dd)
schedule_date = "2023-04-14"  # 預測資料日期
actual_date = "2023-04-14"    # 實際負載日期

def run_milp_schedule(df_slice, initial_soc, battery_capacity, max_power, penalty_per_kw, signed_contract_capacity):
    n = len(df_slice)
    hours = range(n)
    rates = df_slice["TOU_price"].tolist()
    load = df_slice["predicted_p"].tolist()

    model = LpProblem("BESS_Optimization", LpMinimize)
    grid = LpVariable.dicts("Grid", hours, 0)
    charge = LpVariable.dicts("Charge", hours, 0, max_power)
    discharge = LpVariable.dicts("Discharge", hours, 0, max_power)
    contract_peak = LpVariable("Contract_Peak", lowBound=0)
    charge_discharge = LpVariable.dicts("Charge_Discharge", hours, 0, 1, cat=LpBinary)
    battery_energy = LpVariable.dicts("Battery_Energy", hours, 0, battery_capacity)

    model += lpSum(grid[t] * rates[t] * interval_hour for t in hours) + contract_peak * penalty_per_kw

    for t in hours:
        rolling_window = 15
        valid_max_index = n - rolling_window + 1
        for i in range(n - rolling_window + 1):
            grid_slice = [grid[t] for t in range(i, i + rolling_window) if t in grid]
        if len(grid_slice) == rolling_window:  # 確保長度正確才加入限制
            model += contract_peak >= lpSum(grid_slice) / rolling_window
        model += grid[t] + discharge[t] >= load[t] + charge[t]
        model += grid[t] <= contract_peak
        model += discharge[t] <= load[t]
        if t == 0:
            model += battery_energy[t] == initial_soc + (charge[t] - discharge[t]) * h
        else:
            model += battery_energy[t] == battery_energy[t-1] + (charge[t] - discharge[t]) * h
        model += battery_energy[t] >= SOC_min_base
        model += battery_energy[t] <= SOC_max_base
        model += charge[t] <= max_power * (1 - charge_discharge[t])
        model += discharge[t] <= max_power * charge_discharge[t]
        model += grid[t] >= 100
    for t in hours[1:]:
        # 放電變化限制
        model += discharge[t] - discharge[t-1] <= max_ramp_dis
        model += discharge[t-1] - discharge[t] <= max_ramp_dis

        # 放電變化限制
        model += charge[t] - charge[t-1] <= max_ramp_charge
        model += charge[t-1] - charge[t] <= max_ramp_charge
    status = model.solve()
    print(f"MILP solver status: {status}")

    return {
        "grid": [grid[t].varValue for t in hours],
        "charge": [charge[t].varValue for t in hours],
        "discharge": [discharge[t].varValue for t in hours],
        "battery_energy": [battery_energy[t].varValue for t in hours],
        "contract_peak": contract_peak.varValue,
    }

def simulate_actual_with_predicted_strategy(load_actual, charge_pred, discharge_pred, initial_soc,
                                            SOC_min, SOC_max, interval_hour=1/60):#-------------------改15分鐘
    soc = initial_soc
    soc_list = []
    grid_power_list = []
    for t in range(len(load_actual)):
        c = charge_pred[t] if t < len(charge_pred) else 0
        d = discharge_pred[t] if t < len(discharge_pred) else 0
        soc = soc + (c - d) * interval_hour
        soc = max(min(soc, SOC_max), SOC_min)
        soc_list.append(soc)
        grid_power = load_actual[t] + c - d
        grid_power_list.append(grid_power)
    return soc, soc_list, grid_power_list

def dynamic_schedule_with_actual_load(df_pred, df_actual,
                                      battery_capacity, max_power, penalty_per_kw, signed_contract_capacity,
                                      initial_soc, interval_min=15):
    unique_sample_indices = sorted(df_pred['sample_idx'].unique())
    soc = initial_soc
    results = []
    for i, sample_idx in enumerate(unique_sample_indices):
        # 預測：根據 sample_idx 切片
        df_pred_slice = df_pred[(df_pred['sample_idx'] == sample_idx) & (df_pred['time'] <= '2023-04-14 23:59:00')].copy() #------改日期
        print(df_pred_slice.shape)        # (列數, 欄數)    
        # 實際：用 iloc 切出對應第 i 段
        start_minute = i * interval_min
        df_actual_slice = df_actual.iloc[start_minute:start_minute + interval_min].copy()

        if df_pred_slice.empty or df_actual_slice.empty:
            continue

        # 執行 MILP 排程
        schedule_result = run_milp_schedule(df_pred_slice, soc, battery_capacity, max_power, penalty_per_kw, signed_contract_capacity)

        # 用預測排程行為去模擬實際負載下的SOC與電網功率
        soc, soc_list, grid_power_list = simulate_actual_with_predicted_strategy(
            df_actual_slice["power"].tolist(),
            schedule_result["charge"][:interval_min],
            schedule_result["discharge"][:interval_min],
            soc, SOC_min_base, SOC_max_base, interval_hour=interval_hour)

        results.append({
            "start_minute": start_minute,
            "end_minute": start_minute + interval_min,
            "schedule": schedule_result,
            "soc_simulated": soc_list,
            "grid_power_simulated": grid_power_list,
            "actual_load": df_actual_slice["power"].tolist()
        })
        
    return results

# ==== 主程式 ====
try:
    base_dir = os.path.dirname(__file__)
except NameError:
    base_dir = os.getcwd()

data_dir = os.path.join(base_dir, "data")

# 載入預測資料 (1/14)
pred_path = os.path.join(data_dir, "all_window_preds_mix_new_dynamic.csv")   #------改預測檔案
df_pred_raw = pd.read_csv(pred_path)
df_pred_raw.columns = df_pred_raw.columns.str.lower()
# 假設 df_pred_raw 已經有 time 是 datetime 格式，sample_idx 是欄位
df_pred_raw['time'] = pd.to_datetime(df_pred_raw['time'])

# 建立一個空的 list 裝所有 resample 後的 sample
resampled_list = []

# 對每個 sample_idx 分開 resample
for sample_idx in df_pred_raw['sample_idx'].unique():
    df_sample = df_pred_raw[df_pred_raw['sample_idx'] == sample_idx].copy()
    df_sample.set_index('time', inplace=True)

    df_resampled = (
        df_sample[['predicted_p']]  # 只針對 power 做 resample
        .resample('1min')
        .mean()
        .interpolate()
        .reset_index()
    )
    # 補回 sample_idx
    df_resampled['sample_idx'] = sample_idx

    # 加進總列表
    resampled_list.append(df_resampled)

# 合併所有 sample
df_pred = pd.concat(resampled_list, ignore_index=True)

# 補 TOU 電價欄位
df_pred['TOU_price'] = df_pred['time'].dt.hour.map(lambda h: 5.78 if 9 <= h < 24 else 2.32)

# 載入實際資料 (1/14)
actual_path = os.path.join(data_dir, "2023-0401-0430electricity_value_record.csv") #------------改實際檔案
df_actual_raw = pd.read_csv(actual_path)
df_actual_raw.columns = df_actual_raw.columns.str.lower()
df_actual_raw['time'] = pd.to_datetime(df_actual_raw['time'])
df_actual_raw.rename(columns={'p': 'power'}, inplace=True)
df_actual_raw.set_index('time', inplace=True)
df_actual_filtered = df_actual_raw[df_actual_raw.index.date == pd.to_datetime(actual_date).date()]
df_actual = df_actual_filtered.resample('1min').mean().reset_index()
df_actual['power'] = df_actual['power'].interpolate()

# 執行動態排程 + 模擬
schedule_results = dynamic_schedule_with_actual_load(
    df_pred, df_actual,
    battery_capacity, max_power, penalty_per_kw, signed_contract_capacity,
    initial_soc, interval_min=interval_min
)

print(df_pred.shape)  # 看總筆數
print(df_pred['sample_idx'].unique())  # 看有哪些 sample_idx
print(df_pred['sample_idx'].value_counts())  # 每個 sample_idx 有幾筆
print(df_pred[df_pred["sample_idx"] == 0].shape)  # 看 0 的到底有幾筆

# 合併結果並輸出CSV
time_list, load_list, charge_list, discharge_list, grid_list, soc_list = [], [], [], [], [], []

for segment in schedule_results:
    start_minute = segment["start_minute"]
    sched = segment["schedule"]
    idx_range = range(start_minute, start_minute + interval_min)

    time_list.extend(df_actual.iloc[idx_range]["time"].tolist())
    load_list.extend(df_actual.iloc[idx_range]["power"].tolist())
    charge_list.extend(sched["charge"][:interval_min])
    discharge_list.extend(sched["discharge"][:interval_min])
    grid_power_segment = []
    for i in range(interval_min):
        grid_power_segment.append(df_actual.iloc[idx_range]["power"].tolist()[i] - (sched["discharge"][i] - sched["charge"][i]))
    grid_list.extend(grid_power_segment)
    soc_list.extend(sched["battery_energy"][:interval_min])

output_df = pd.DataFrame({
    "Time": time_list,
    "Load (kW)": load_list,
    "Charge (kW)": charge_list,
    "Discharge (kW)": discharge_list,
    "Grid Power (kW)": grid_list,
    "SOC (kWh)": soc_list,
    "SOC (%)": [s / battery_capacity * 100 for s in soc_list]
})

output_df = output_df.drop_duplicates(subset="Time").sort_values(by="Time").reset_index(drop=True)

output_dir = os.path.join(base_dir, "output")
os.makedirs(output_dir, exist_ok=True)
output_csv_path = os.path.join(output_dir, f"dynamic_schedule_{schedule_date}.csv")
output_df.to_csv(output_csv_path, index=False)
print(f"動態排程結果已輸出至：{output_csv_path}")

def calculate_costs_with_comparison(df_scheduled, df_unscheduled, contract_capacity, penalty_per_kw, basic_fee_per_kw_per_month=223.6):
    interval_hour = 1 / 60
    daily_basic_fee = contract_capacity * basic_fee_per_kw_per_month / 30

    def calc_variable_cost(df):
        grid_power = df["Grid Power (kW)"].values
        tou_price = df["Time"].dt.hour.map(lambda h: 5.78 if 9 <= h < 24 else 2.32).values
        return np.sum(grid_power * tou_price * interval_hour)

    variable_cost_scheduled = calc_variable_cost(df_scheduled)
    variable_cost_unscheduled = calc_variable_cost(df_unscheduled)

    def calc_max_demand(df):
        grid_power = df["Grid Power (kW)"].values
        rolling_window = 15
        max_demand = 0
        for i in range(len(grid_power) - rolling_window + 1):
            window_avg = np.mean(grid_power[i:i + rolling_window])
            if window_avg > max_demand:
                max_demand = window_avg
        return max_demand

    max_demand_scheduled = calc_max_demand(df_scheduled)
    max_demand_unscheduled = calc_max_demand(df_unscheduled)

    def calc_penalty(max_demand):
        exceed_kw = max(0, max_demand - contract_capacity)
        return exceed_kw * penalty_per_kw

    penalty_scheduled = calc_penalty(max_demand_scheduled)
    penalty_unscheduled = calc_penalty(max_demand_unscheduled)

    total_cost_scheduled = daily_basic_fee + variable_cost_scheduled + penalty_scheduled
    total_cost_unscheduled = daily_basic_fee + variable_cost_unscheduled + penalty_unscheduled

    return {
        "daily_basic_fee": daily_basic_fee,
        "variable_cost_scheduled": variable_cost_scheduled,
        "variable_cost_unscheduled": variable_cost_unscheduled,
        "max_demand_scheduled": max_demand_scheduled,
        "max_demand_unscheduled": max_demand_unscheduled,
        "penalty_scheduled": penalty_scheduled,
        "penalty_unscheduled": penalty_unscheduled,
        "total_cost_scheduled": total_cost_scheduled,
        "total_cost_unscheduled": total_cost_unscheduled
    }


# 模擬未排程狀態：Grid Power = Load (全靠電網買電)
df_unscheduled = output_df.copy()
df_unscheduled["Grid Power (kW)"] = df_unscheduled["Load (kW)"]

# 計算電費
costs = calculate_costs_with_comparison(output_df, df_unscheduled,
                                        signed_contract_capacity, penalty_per_kw)

# 印出結果
print("\n===== 電費結果統整 =====")
print(f"每日基本費(/30天)          : {costs['daily_basic_fee']:.2f} 元")
print(f"每日流動電費               : {costs['variable_cost_scheduled']:.2f} 元")
print(f"未經調度的每日流動電費成本  : {costs['variable_cost_unscheduled']:.2f} 元")
print(f"當日平均最大需量           : {costs['max_demand_scheduled']:.2f} kW")
print(f"當日未調度平均最大需量      : {costs['max_demand_unscheduled']:.2f} kW")
print(f"實際簽約容量               : {signed_contract_capacity} kW")
print(f"超約罰金                   : {costs['penalty_scheduled']:.2f} 元")
print(f"未調度超約罰金             : {costs['penalty_unscheduled']:.2f} 元")
print("功率因數剛好 80%，無加成或折扣")
print(f"功率因數調整後日總電費：{costs['total_cost_scheduled']:.2f} 元")
print(f"未經調度的功率因數調整後日總電費：{costs['total_cost_unscheduled']:.2f} 元")

# 畫圖
battery_power = np.array(output_df["Discharge (kW)"]) - np.array(output_df["Charge (kW)"])
plt.figure(figsize=(14, 6))
plt.bar(output_df["Time"], output_df["Load (kW)"], width=0.01, label="Load (kW)", color='orange')
plt.plot(output_df["Time"], battery_power, label="PCS (Discharge - Charge)", color='red')
plt.plot(output_df["Time"], output_df["Grid Power (kW)"], label="Grid Power (kW)", color='green')
plt.ylabel("Power (kW)")
plt.ylim(-500, 2000)

ax2 = plt.twinx()
plt.plot(output_df["Time"], output_df["SOC (%)"], label="SOC (%)", color='blue')
plt.ylabel("SOC (%)")
plt.ylim(0, 100)

plt.title(f"BESS Dynamic Scheduling & Simulation for {schedule_date}")
plt.legend(loc="upper left")
plt.tight_layout()
plt.show()
