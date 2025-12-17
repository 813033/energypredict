import os
import pandas as pd
import json
import paho.mqtt.client as mqtt
import time
import datetime

#發布預測結果到MQTT(prediction/load)並同時儲存成CSV檔（含sample_idx）
def publish_and_save_schedule(df, sample_idx, output_dir="output", topic="prediction/load"):
    os.makedirs(output_dir, exist_ok=True)

    filename = os.path.join(output_dir, f"pred_load_output{sample_idx}.csv")
    df.to_csv(filename, index=False, encoding='utf-8-sig')

    client = mqtt.Client()
    client.connect("localhost", 1883, 60)
    total_flag = 0

    for _, row in df.iterrows():
        created_at_str = pd.to_datetime(row["time"]).isoformat()
        payload = {
            "times": created_at_str,
            "pred_vals": round(row["predicted_p"], 3),
            "sample_idx":sample_idx,
        }
        client.publish(topic, json.dumps(payload))
        total_flag += 1
        time.sleep(0.001)

    print(f"Published successful ,total : {total_flag} size (sample_idx={sample_idx})")
    client.disconnect()

#定時發送判斷
def wait_until_next_15min_slot():
    print("wait to next published time...")
    while True:
        now = datetime.datetime.now()
        millisecond = now.microsecond // 1000
        if now.minute % 1 == 0 and now.second == 0 and now.second == 0 and millisecond < 50:
            print(f"start to publish{now.strftime('%H:%M:%S')}")
            break
        time.sleep(0.001)   
