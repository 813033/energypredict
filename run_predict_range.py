#此副程式用於接收開啟整個專案的啟動程式(包含將格式轉譯成各.py能讀懂的指令 ex.python run_predict_range.py --user-start "2023-04-19" --user-end "2023-04-20" --script mix2拆.py)
import argparse
import sys
import subprocess
from datetime import datetime, timedelta, date

DATA_MIN = date(2022, 12, 1)   #原始資料最小日
DATA_MAX = date(2023, 4, 30)   #原始資料最大日

SELECT_MIN = DATA_MIN + timedelta(days=1)  #2022-12-02
SELECT_MAX = DATA_MAX - timedelta(days=1)  #2023-04-29

def parse_date(s: str) -> date:
    s = s.strip().replace("/", "-")
    return datetime.strptime(s, "%Y-%m-%d").date()

def main():
    p = argparse.ArgumentParser(description="逐日重啟預測（每天用 D-1 ~ D+1 作為參數）")
    p.add_argument("--user-start", required=True, help='起日：YYYY-MM-DD（例如 2023-02-10）')
    p.add_argument("--user-end",   required=True, help='迄日：YYYY-MM-DD（例如 2023-02-25）')
    p.add_argument("--script",     default="mix2拆.py", help="預測程式檔名/路徑")
    p.add_argument("--pass-args",  default="", help='傳給預測程式的其他參數')
    args = p.parse_args()

    start_d = parse_date(args.user_start)
    end_d   = parse_date(args.user_end)
    if end_d < start_d:
        start_d, end_d = end_d, start_d

    # 區間檢查 必須完全落在可選日期內
    if start_d < SELECT_MIN or end_d > SELECT_MAX:
        msg = (
            f"[ERROR] 要求的日期 {start_d} ~ {end_d} 超出可用範圍。\n"
            f"原始資料可用天數：{DATA_MIN} ~ {DATA_MAX}\n"
            f"因預測需要 D-1 與 D+1，實際可選日期：{SELECT_MIN} ~ {SELECT_MAX}\n"
            f"請調整後再試。"
        )
        raise SystemExit(msg)

    cur = start_d
    while cur <= end_d:
        left  = (cur - timedelta(days=1)).strftime("%Y-%m-%d")
        right = (cur + timedelta(days=1)).strftime("%Y-%m-%d")

        cmd = [sys.executable, args.script, "--start", left, "--end", right]
        if args.pass_args.strip():
            cmd.extend(args.pass_args.strip().split())

        print(f"\n[run] 目標日 {cur}  →  --start {left} --end {right}")
        print("      CMD:", " ".join(cmd))
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[ERROR] {cur} 執行失敗，returncode={r.returncode}（已中止）")
            sys.exit(r.returncode)

        cur += timedelta(days=1)

    print("\n全部日期跑完")

if __name__ == "__main__":
    main()
