from matplotlib.animation import FuncAnimation
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False
from sklearn.preprocessing import MinMaxScaler
from mysql.connector import pooling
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
# ================== 參數 ==================
SEQ_LEN = 96
PRED_LEN = 96
HIDDEN_DIM = 64
NUM_LAYERS = 2
MODEL_PATH = "power_encoder_decoder_model2.pth" 
FILE_LIST = [
    "C:/Users/KarBe/Desktop/BESS_predict/input/2022-1201-1231電力數值紀錄.csv",
    "C:/Users/KarBe/Desktop/BESS_predict/input/2023-0101-0131電力數值紀錄.csv",
    "C:/Users/KarBe/Desktop/BESS_predict/input/2023-0201-0228電力數值紀錄.csv",
    "C:/Users/KarBe/Desktop/BESS_predict/input/2023-0301-0331電力數值紀錄.csv",
    "C:/Users/KarBe/Desktop/BESS_predict/input/2023-0401-0430電力數值紀錄.csv",
    ]


# START_DATE = pd.to_datetime('2023-03-02 00:00:00')
# END_DATE   = pd.to_datetime('2023-04-30 00:00:00')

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

# ================== 資料處理 ==================
def generate_taiwan_holiday():
    holidays = pd.to_datetime([
        '2022-01-01','2022-01-31','2022-02-01','2022-02-02','2022-02-03','2022-02-04','2022-02-28',
        '2022-04-04','2022-04-05','2022-06-03','2022-09-09','2022-10-10',
        '2023-01-01','2023-01-02','2023-01-20','2023-01-21','2023-01-22','2023-01-23','2023-01-24',
        '2023-01-25','2023-01-26','2023-02-28','2023-04-03','2023-04-04','2023-04-05',
        '2023-06-22','2023-09-29','2023-10-09','2023-10-10'
    ])
    makeup = pd.to_datetime([
        '2022-01-22','2022-02-12','2022-09-03','2022-10-08',
        '2023-01-07','2023-02-04','2023-03-25','2023-05-20','2023-06-17','2023-09-23'
    ])
    all_days = pd.date_range('2022-01-01','2023-12-31',freq='D')
    weekends = all_days[all_days.weekday>=5]
    weekends = weekends[~weekends.isin(makeup)]
    final_holidays = pd.to_datetime(sorted(set(holidays.tolist()+weekends.tolist())))
    return final_holidays

final_holidays = generate_taiwan_holiday()

def add_time_features(df):
    df['hour'] = df['time'].dt.hour
    df['minute'] = df['time'].dt.minute
    df['day_of_week'] = df['time'].dt.day_of_week
    df['day_of_month'] = df['time'].dt.day
    df['days_in_month'] = df['time'].dt.days_in_month

    df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
    df['minute_sin'] = np.sin(2*np.pi*df['minute']/60)
    df['minute_cos'] = np.cos(2*np.pi*df['minute']/60)
    df['day_of_month_sin'] = np.sin(2*np.pi*df['day_of_month']/df['days_in_month'])
    df['day_of_month_cos'] = np.cos(2*np.pi*df['day_of_month']/df['days_in_month'])
    df['day_of_week_sin'] = np.sin(2*np.pi*df['day_of_week']/7)
    df['day_of_week_cos'] = np.cos(2*np.pi*df['day_of_week']/7)

    df['is_holiday'] = df['time'].dt.normalize().isin(final_holidays).astype(int)
    df['iswork'] = 1 - df['is_holiday'] 
    df['workday_and_day_of_week_sin'] = (1-df['is_holiday']) * df['day_of_week_sin']
    df['workday_and_day_of_week_cos'] = (1-df['is_holiday']) * df['day_of_week_cos']
    df['holiday_and_day_of_week_sin'] = df['is_holiday'] * df['day_of_week_sin']
    df['holiday_and_day_of_week_cos'] = df['is_holiday'] * df['day_of_week_cos']
    return df

# 讀檔與重採樣
df = pd.concat([pd.read_csv(f) for f in FILE_LIST], ignore_index=True)
df = df.drop_duplicates(subset='time', keep='first')
df['time'] = pd.to_datetime(df['time'], format='%Y/%m/%d %H:%M')
df.set_index('time', inplace=True)
full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq='1min')
df = df.reindex(full_index)
df.ffill(inplace=True)
df.bfill(inplace=True)
df = df.resample('15min').mean().reset_index().rename(columns={'index':'time'})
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
# 截取要播放的區間
df = df[(df['time'] >= start_date) & (df['time'] <= end_date)].reset_index(drop=True)
df['p'] = df['p'].ffill().bfill()

df = add_time_features(df)

time_features = [
    'hour_sin','hour_cos','minute_sin','minute_cos',
    'workday_and_day_of_week_sin','workday_and_day_of_week_cos',
    'day_of_month_sin','day_of_month_cos',
    'is_holiday',
    'holiday_and_day_of_week_sin','holiday_and_day_of_week_cos'
]

# 標準化
scaler_features = MinMaxScaler()
scaler_power = MinMaxScaler()
scaled_features = scaler_features.fit_transform(df[time_features])
scaled_power = scaler_power.fit_transform(df[['p']])  # (N,1)

# 建序列
def create_sequences(features, power, seq_length, pred_length):
    X_past, X_future, y = [], [], []
    last_start = len(features) - seq_length - pred_length + 1
    for i in range(last_start):
        X_past.append(power[i:i+seq_length])                                  # (seq,1)
        X_future.append(features[i+seq_length:i+seq_length+pred_length])      # (pred,F)
        y.append(power[i+seq_length:i+seq_length+pred_length])                # (pred,1)
    return np.array(X_past), np.array(X_future), np.array(y)
def generate_prediction_times(df, seq_length, pred_length):
    all_sample_times = []
    last_start = len(df) - seq_length - pred_length + 1
    for i in range(last_start):
        # 获取预测区间的时间戳
        pred_times = df['time'].iloc[i+seq_length:i+seq_length+pred_length]
        all_sample_times.append(pred_times)
    return all_sample_times
X_past, X_future, y = create_sequences(scaled_features, scaled_power, SEQ_LEN, PRED_LEN)
all_sample_times = generate_prediction_times(df, SEQ_LEN, PRED_LEN)
X = scaled_power
# 模型
class EncoderDecoderModel(nn.Module):
    def __init__(self, past_dim, future_dim, hidden_dim, num_layers, output_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.encoder = nn.LSTM(
            input_size=past_dim,
            hidden_size=hidden_dim * 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.peak_attention = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        self.decoder = nn.LSTM(
            input_size=future_dim + 1,
            hidden_size=hidden_dim * 4,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3
        )

        self.fc_peak = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, output_dim)
        )
        self.fc_normal = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, output_dim)
        )

    def forward(self, x_past, x_future, targets=None, teacher_forcing_ratio=0.0):
        B = x_past.size(0)
        _, (hidden, cell) = self.encoder(x_past)
        hidden_forward = hidden[-2]
        hidden_backward = hidden[-1]
        encoder_hidden = torch.cat([hidden_forward, hidden_backward], dim=1)

        peak_weight = self.peak_attention(encoder_hidden)

        decoder_hidden = encoder_hidden.unsqueeze(0).repeat(self.num_layers, 1, 1)
        decoder_cell = decoder_hidden.clone()
        decoder_input = torch.zeros(B, 1, 1, device=x_past.device)

        outputs = []
        pred_len = x_future.size(1)
        for t in range(pred_len):
            current_future = x_future[:, t:t+1, :]
            decoder_in = torch.cat([decoder_input, current_future], dim=2)

            output, (decoder_hidden, decoder_cell) = self.decoder(
                decoder_in, (decoder_hidden, decoder_cell)
            )

            peak_pred = self.fc_peak(output.squeeze(1))
            normal_pred = self.fc_normal(output.squeeze(1))
            prediction = peak_weight * peak_pred + (1 - peak_weight) * normal_pred

            outputs.append(prediction)
            decoder_input = prediction.unsqueeze(2)

        return torch.stack(outputs, dim=1)

# 建模與載入權重
model = EncoderDecoderModel(
    past_dim=X_past.shape[2],
    future_dim=X_future.shape[2],
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    output_dim=1
).to(device)
state = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state)
model.eval()
with torch.no_grad():
    Xp_tensor = torch.tensor(X_past, dtype=torch.float32).to(device)
    Xf_tensor = torch.tensor(X_future, dtype=torch.float32).to(device)
    preds = model(Xp_tensor, Xf_tensor).cpu().numpy()  # (num_windows, pred_len, 1)

# 反標準化 
min_p = scaler_power.data_min_[0]
max_p = scaler_power.data_max_[0]
preds_rescaled = preds.reshape(preds.shape[0], preds.shape[1])
preds_rescaled = preds_rescaled * (max_p - min_p) + min_p
y_true_rescaled = y.reshape(y.shape[0], y.shape[1])
y_true_rescaled = y_true_rescaled * (max_p - min_p) + min_p
n_steps = SEQ_LEN
prediction_length = PRED_LEN
num_frames = preds_rescaled.shape[0]
from publish_pred_load_mqtt import publish_and_save_schedule, wait_until_next_15min_slot  # 保留原發送函式
records = []
for sample_idx in range(len(preds_rescaled)):
    # 1. 取得資料
    times = all_sample_times[sample_idx]
    pred_vals = preds_rescaled[sample_idx]
    
    df_one = pd.DataFrame({
        'time': times,
        'predicted_p': pred_vals,
        'sample_idx': sample_idx,
    })
    
    # 2. 處理時間與時區
    ts0 = pd.Timestamp(df_one['time'].iloc[0])
    if ts0.tzinfo is None:
        ts0_local = ts0.tz_localize('Asia/Taipei')
    else:
        ts0_local = ts0.tz_convert('Asia/Taipei')
        
    df_one['time'] = df_one['time'].dt.tz_localize('Asia/Taipei').apply(lambda x: x.isoformat())

    # 計算 idx_in_day
    job_date = ts0_local.date().isoformat()
    idx_in_day = ((ts0_local.hour * 60 + ts0_local.minute) // 15) % 96

    # ★★★★★ [斷頭台] 關鍵修改 ★★★★★
    # 如果 idx 回到了 0 (00:00)，而且這不是程式剛開始的第一筆 (sample_idx > 0)
    # 代表已經跑完昨天最後一筆 (95)，現在溢出到隔天了。
    # 直接砍斷 (break)，不要發送，讓 run_predict_range.py 啟動下一個 mix2.py 來處理隔天。
    if idx_in_day == 0 and sample_idx > 0:
        print(f"[cut] 偵測到跨日資料 ({job_date} idx=0)，本程式任務結束，停止發送。")
        break
    # ★★★★★★★★★★★★★★★★★★★★★★★

    # 3. 存檔
    df_one.to_csv(
        f'C:/Users/KarBe/Desktop/BESS_predict/output/pred_load_output{sample_idx}.csv',
        index=False, encoding='utf-8-sig'
    )

    # 4. 發送 MQTT
    publish_and_save_schedule(df_one, sample_idx)

    # 5. 寫入資料庫
    seed_job_pending(job_date, idx_in_day)

    print(f"[wait] {job_date} idx={idx_in_day} (sample={sample_idx}) 等待排程完成 ...")
    
    # 6. 等待完成
    ok = wait_job_done(job_date, idx_in_day, timeout=30.0)
    
    if not ok:
        print(f"[skip] {job_date} idx={idx_in_day} 未完成（FAILED/逾時），繼續下一筆")
        continue

    print(f"[done] {job_date} idx={idx_in_day} 完成")

    # 7. 觸發結算
    if idx_in_day == 0:
        print(f"[gate] {job_date} idx=0 等待首筆日內總結 (sequence=0) 完成 ...")
        if not wait_summary_done(job_date, sequence=0, timeout=30.0):
            print(f"[gate] {job_date} 首筆總結失敗")
            break
        print(f"[gate] {job_date} 首筆總結完成")

    if idx_in_day == 95:
        print(f"[gate] {job_date} idx=95 等待日結完成 ...")
        if not wait_summary_done(job_date, timeout=30.0):
            print(f"[gate] {job_date} 日結失敗")
            break
        print(f"[gate] {job_date} 日結完成")
print("每個滑動視窗的預測結果都已分別存成 pred_load_output編號.csv")