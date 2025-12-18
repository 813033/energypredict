from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from mysql.connector import pooling
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pytz
import requests, time
import datetime
tz = pytz.timezone("Asia/Taipei")
import argparse
import mysql.connector
parser = argparse.ArgumentParser()
parser.add_argument("--start", required=True, help="起始時間，例：2023-02-10 或 2023-02-10 00:00:00")
parser.add_argument("--end",   required=True, help="結束時間，例：2023-02-20 或 2023-02-20 23:59:59")
args = parser.parse_args()
# -------- 參數設定 --------
n_steps = 96
prediction_length = 96
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DBCONF = dict(
    host="127.0.0.1",
    user="root",
    password="dhf990623e71",
    database="energy_system",
)
POOL = pooling.MySQLConnectionPool(pool_name="sched_pool", pool_size=5, **DBCONF)

#輪詢DB等待指定 (job_date, idx) 任務完成（DONE成功/FAILED失敗/逾時）
def wait_job_done(job_date: str, idx: int, timeout: float = 180.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        cnx = POOL.get_connection()
        try:
            cur = cnx.cursor()
            cur.execute(
                "SELECT status, last_error FROM schedule_job WHERE job_date=%s AND idx=%s",
                (job_date, idx),
            )
            row = cur.fetchone()
        finally:
            try: cur.close()
            except: pass
            cnx.close() 

        if row:
            status, last_error = row
            if status == "DONE":
                return True
            if status == "FAILED":
                print(f"[job FAILED] {job_date}#idx={idx}: {last_error}")
                return False

        time.sleep(0.5)  #基本輪詢間隔 避免太快導致crash
    print(f"[job TIMEOUT] {job_date}#idx={idx}")
    return False

#若 (job_date, idx) 不存在就插入PENDING 存在但為NULL/FAILED就改回PENDING 已是PEND於(DB:schedule_jobschedule_job)
def seed_job_pending(job_date: str, idx: int):
    cnx = mysql.connector.connect(**DBCONF); cur = cnx.cursor()
    try:
        cur.execute("""
            SELECT status FROM schedule_job
            WHERE job_date=%s AND idx=%s
            LIMIT 1
        """, (job_date, idx))
        row = cur.fetchone()

        if row is None:
            cur.execute("""
                INSERT INTO schedule_job (job_date, idx, status, created_at, updated_at)
                VALUES (%s, %s, 'PENDING', NOW(), NOW())
            """, (job_date, idx))
            print(f"[queue] {job_date}#idx={idx} → INSERT PENDING")
        else:
            status = row[0]
            if status is None or status == "FAILED":
                cur.execute("""
                    UPDATE schedule_job
                    SET status='PENDING', last_error=NULL, updated_at=NOW()
                    WHERE job_date=%s AND idx=%s
                """, (job_date, idx))
                print(f"[queue] {job_date}#idx={idx} ({status}) → UPDATE PENDING")
            else:
                print(f"[queue] {job_date}#idx={idx} 已是 {status}，略過")
        cnx.commit()
    finally:
        cur.close(); cnx.close()

#等到後端summary有資料（指定 sequence）再回True
def wait_summary_done(date_str: str, sequence: int = 1, timeout: float = 180.0) -> bool:
    deadline = time.time() + timeout
    url = f"http://localhost:8080/api/schedule-summary/{date_str}"
    while time.time() < deadline:
        try:
            r = requests.get(url, params={"sequence": sequence}, timeout=5)
            if r.ok and r.json():
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


# -------- 載入資料 --------
file_list = [
    "C:/Users/KarBe/Desktop/BESS_predict/input/2022-1201-1231電力數值紀錄.csv",
    "C:/Users/KarBe/Desktop/BESS_predict/input/2023-0101-0131電力數值紀錄.csv",
    "C:/Users/KarBe/Desktop/BESS_predict/input/2023-0201-0228電力數值紀錄.csv",
    "C:/Users/KarBe/Desktop/BESS_predict/input/2023-0301-0331電力數值紀錄.csv",
    "C:/Users/KarBe/Desktop/BESS_predict/input/2023-0401-0430電力數值紀錄.csv",
    ]
df = pd.concat([pd.read_csv(f) for f in file_list], ignore_index=True)
df = df.drop_duplicates(subset='time', keep='first')
df['time'] = pd.to_datetime(df['time'], format='%Y/%m/%d %H:%M')
df.set_index('time', inplace=True)
full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq='1min')
df = df.reindex(full_index)
df.ffill(inplace=True)
df.bfill(inplace=True)
df = df.resample('15min').mean().reset_index()
df = df.rename(columns={'index': 'time'})

#篩選日期區間
#允許只給日期或日期時間
start_date = pd.to_datetime(args.start)
end_date   = pd.to_datetime(args.end)
#若只給到日期補到一天結尾
if start_date.time() == datetime.time(0, 0, 0) and len(args.start) <= 10:
    start_date = start_date.replace(hour=0, minute=0, second=0)
if end_date.time() == datetime.time(0, 0, 0) and len(args.end) <= 10:
    end_date = end_date.replace(hour=23, minute=59, second=59)
#反了交換
if start_date > end_date:
    start_date, end_date = end_date, start_date

df = df[(df['time'] >= start_date) & (df['time'] <= end_date)].reset_index(drop=True)

def generate_taiwan_holiday():
    holidays = pd.to_datetime([
        '2022-01-01', '2022-01-31', '2022-02-01', '2022-02-02', '2022-02-03', '2022-02-04', '2022-02-28',
        '2022-04-04', '2022-04-05', '2022-06-03', '2022-09-09', '2022-10-10',
        '2023-01-01', '2023-01-02', '2023-01-20', '2023-01-21', '2023-01-22', '2023-01-23', '2023-01-24',
        '2023-01-25', '2023-01-26', '2023-02-28', '2023-04-03', '2023-04-04', '2023-04-05',
        '2023-06-22', '2023-09-29', '2023-10-09', '2023-10-10'
    ])
    makeup = pd.to_datetime([
        '2022-01-22', '2022-02-12', '2022-09-03', '2022-10-08',
        '2023-01-07', '2023-02-04', '2023-03-25', '2023-05-20', '2023-06-17', '2023-09-23'
    ])
    all_days = pd.date_range('2022-01-01', '2023-12-31', freq='D')
    weekends = all_days[all_days.weekday >= 5]
    weekends = weekends[~weekends.isin(makeup)]
    final_holidays = pd.to_datetime(sorted(set(holidays.tolist() + weekends.tolist())))
    return final_holidays

final_holidays = generate_taiwan_holiday()

def add_time_features(df):
    df['hour'] = df['time'].dt.hour
    df['minute'] = df['time'].dt.minute
    df['day_of_week'] = df['time'].dt.day_of_week
    df['day_of_month'] = df['time'].dt.day
    df['days_in_month'] = df['time'].dt.days_in_month
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)
    df['day_of_month_sin'] = np.sin(2 * np.pi * df['day_of_month'] / df['days_in_month'])
    df['day_of_month_cos'] = np.cos(2 * np.pi * df['day_of_month'] / df['days_in_month'])
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['is_holiday'] = df['time'].dt.normalize().isin(final_holidays).astype(int)
    df['iswork']=(1 - df['is_holiday'])
    df['is_11_to_13'] = df['hour'].apply(lambda x: 1 if 11 <= x <= 13 else 0)
    df['workday_and_day_of_week_sin'] = (1 - df['is_holiday']) * df['day_of_week_sin']
    df['workday_and_day_of_week_cos'] = (1 - df['is_holiday']) * df['day_of_week_cos']
    df['holiday_and_day_of_week_sin'] = df['is_holiday'] * df['day_of_week_sin']
    df['holiday_and_day_of_week_cos'] = df['is_holiday'] * df['day_of_week_cos']
    return df

df = add_time_features(df)

time_features = [
    'hour_sin', 'hour_cos', 'minute_sin', 'minute_cos',
    'workday_and_day_of_week_sin', 'workday_and_day_of_week_cos',
    'day_of_month_sin', 'day_of_month_cos',
    'is_holiday', 'is_11_to_13',
    'holiday_and_day_of_week_sin', 'holiday_and_day_of_week_cos'
]
past_features = ['p']

df['p'] = df['p'].ffill().bfill()

# --------- 標準化 ---------
scaler_p = MinMaxScaler()
scaled_p = scaler_p.fit_transform(df[past_features])
df_scaled = pd.DataFrame(scaled_p, columns=past_features)
df_scaled['p_original'] = df['p']

scaler_f = MinMaxScaler()
scaled_f = scaler_f.fit_transform(df[time_features])
df_scaled2 = pd.DataFrame(scaled_f, columns=time_features)
df_scaled2['time'] = df['time']

X = df_scaled[past_features].values
y = X[:, 0]

# --- RF 單步預測 ---
X_rf = np.hstack([df_scaled[past_features].values, df_scaled2[time_features].values])
y_rf = df_scaled['p'].values
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_rf, y_rf)
rf_preds = rf.predict(X_rf)

# --- 切片 ---
X_past, X_future, y_lstm, all_sample_times = [], [], [], []
for i in range(len(rf_preds) - n_steps - prediction_length):
    X_past.append(rf_preds[i:i+n_steps].reshape(-1, 1))  # (n_steps, 1)
    future_slice = df_scaled2.iloc[i+n_steps:i+n_steps+prediction_length][time_features].values
    X_future.append(future_slice)
    y_lstm.append(y_rf[i+n_steps:i+n_steps+prediction_length])
    t_pred = df['time'].iloc[i+n_steps:i+n_steps+prediction_length].reset_index(drop=True)
    all_sample_times.append(t_pred)
X_past = np.array(X_past)
X_future = np.array(X_future)
y_lstm = np.array(y_lstm)

# --- 載入 LSTM 模型 ---
class PowerModel(nn.Module):
    def __init__(self, past_n_features, future_n_features, pred_len):
        super().__init__()
        self.lstm = nn.LSTM(input_size=past_n_features, hidden_size=128, batch_first=True, num_layers=2, dropout=0.3)
        self.bn_past = nn.BatchNorm1d(128)
        self.fc_past = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, pred_len)
        )
        self.lstm_future = nn.LSTM(input_size=future_n_features, hidden_size=64, batch_first=True, num_layers=2, dropout=0.3)
        self.bn_future = nn.BatchNorm1d(64)
        self.fc_future = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, pred_len)
        )
        self.final = nn.Linear(pred_len * 2, pred_len)
    def forward(self, x_past, x_future):
        _, (hn, _) = self.lstm(x_past)
        hn_last = hn[-1]
        hn_last = self.bn_past(hn_last)
        x_past_out = self.fc_past(hn_last)
        _, (hn_f, _) = self.lstm_future(x_future)
        hn_f_last = hn_f[-1]
        hn_f_last = self.bn_future(hn_f_last)
        x_future_out = self.fc_future(hn_f_last)
        combined = torch.cat([x_past_out, x_future_out], dim=1)
        out = self.final(combined)
        return out

model = PowerModel(
    past_n_features=X_past.shape[2],
    future_n_features=X_future.shape[2],
    pred_len=prediction_length
).to(device)
model.load_state_dict(torch.load("rf_lstm_power_best.pth", map_location=device))
model.eval()

# --- 預測 ---
with torch.no_grad():
    Xp_tensor = torch.tensor(X_past, dtype=torch.float32).to(device)
    Xf_tensor = torch.tensor(X_future, dtype=torch.float32).to(device)
    preds = model(Xp_tensor, Xf_tensor).cpu().numpy()

# --- 反標準化 ---
min_p = scaler_p.data_min_[0]
max_p = scaler_p.data_max_[0]
preds_rescaled = preds * (max_p - min_p) + min_p

from publish_pred_load_mqtt import publish_and_save_schedule, wait_until_next_15min_slot  # 保留原發送函式

#儲存所有滑動視窗的多步預測結果到CSV
records = []
for sample_idx in range(len(preds_rescaled)):
    #wait_until_next_15min_slot
    times = all_sample_times[sample_idx]
    pred_vals = preds_rescaled[sample_idx]
    df_one = pd.DataFrame({
        'time': times,
        'predicted_p': pred_vals,
        'sample_idx': sample_idx,
    })
    df_one['time'] = df_one['time'].dt.tz_localize('Asia/Taipei').apply(lambda x: x.isoformat())

    #存檔
    df_one.to_csv(
        f'C:/Users/KarBe/Desktop/BESS_predict/output/pred_load_output{sample_idx}.csv',
        index=False, encoding='utf-8-sig'
    )

    #送出預測
    publish_and_save_schedule(df_one, sample_idx)

    #以這個sample的第一筆時間決定job_date
    ts0 = pd.Timestamp(df_one['time'].iloc[0])
    if ts0.tzinfo is not None:
        job_date = ts0.tz_convert('Asia/Taipei').date().isoformat()
    else:
        job_date = ts0.date().isoformat()

    seed_job_pending(job_date, sample_idx)

    print(f"[wait] {job_date}#idx={sample_idx} 等待排程完成 ...")
    ok = wait_job_done(job_date, sample_idx, timeout=30.0)
    if not ok:
        # 若逾時或 FAILED，就跳過這個 idx，避免整批卡死
        print(f"[skip] {job_date}#idx={sample_idx} 未完成（FAILED/逾時），繼續下一筆")
        continue

    print(f"[done] {job_date}#idx={sample_idx} 完成")
    ts0_for_idx = pd.Timestamp(df_one['time'].iloc[0])
    if ts0_for_idx.tzinfo is None:
        ts0_local = ts0_for_idx.tz_localize('Asia/Taipei')
    else:
        ts0_local = ts0_for_idx.tz_convert('Asia/Taipei')

    #15分鐘一格
    idx_in_day = ((ts0_local.hour * 60 + ts0_local.minute) // 15) % 96

    if idx_in_day == 0:
        print(f"[gate] {job_date}#idx=0 等待首筆日內總結 (sequence=0) 完成 ...")
        if not wait_summary_done(job_date, sequence=0, timeout=30.0):
            print(f"[gate] {job_date} 首筆總結逾時/失敗，停止後續發布。")
            break
        print(f"[gate] {job_date} 首筆總結完成。")

    if idx_in_day == 95:
        print(f"[gate] {job_date}#idx=95 等待日結完成 ...")
        if not wait_summary_done(job_date, timeout=30.0):
            #日結沒成功不繼續發隔天 避免前後不同步
            print(f"[gate] {job_date} 日結逾時/失敗，停止後續發布。")
            break
        print(f"[gate] {job_date} 日結完成，允許發布隔天資料。")
print("每個滑動視窗的預測結果都已分別存成 pred_load_output編號.csv")


