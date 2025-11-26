import sqlite3
import datetime
import pandas as pd
import os
import json  # 用於處理字典轉 JSON 字串

class DatabaseManager:
    def __init__(self, db_path="dinesence.db"):
        self.db_path = db_path
        self.init_db()

    def get_connection(self):
        """建立並回傳資料庫連線，並設定逾時機制解決鎖定問題。"""
        # check_same_thread=False 是為了讓 Streamlit 的不同執行緒都能存取
        return sqlite3.connect(
            self.db_path, 
            check_same_thread=False,
            timeout=10.0  # 解決 database is locked 錯誤
        )

    def init_db(self):
        """初始化資料庫結構 (同時建立 Log 表與 Record 表)"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # 1. 建立即時分析日誌表 (原有功能：記錄每一幀/每一秒的狀態)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analysis_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                source_type TEXT,   
                people_count INTEGER,
                emotions TEXT,      
                food_detected TEXT, 
                raw_data TEXT       
            )
        ''')

        # 2. 建立分析總結紀錄表 (記錄一次完整的 Session 結果)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analysis_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                mode TEXT,
                duration_seconds INTEGER,
                nod_count INTEGER,
                shake_count INTEGER,
                emotion_data TEXT,
                leftover_data TEXT,
                ai_insight TEXT
            )
        ''')

        conn.commit()
        conn.close()

    # ==========================================
    # Part 1: 即時日誌功能 (Analysis Logs)
    # ==========================================

    def insert_log(self, source_type, people_count, emotions, food_detected):
        """寫入一筆即時分析數據"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            emotions_str = str(emotions)
            food_str = str(food_detected)

            cursor.execute('''
                INSERT INTO analysis_logs (timestamp, source_type, people_count, emotions, food_detected)
                VALUES (?, ?, ?, ?, ?)
            ''', (current_time, source_type, people_count, emotions_str, food_str))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"DB Log Error: {e}") 
            return False

    def get_recent_logs(self, limit=100):
        """讀取最近的 N 筆日誌數據"""
        conn = self.get_connection()
        query = "SELECT * FROM analysis_logs ORDER BY timestamp DESC LIMIT ?"
        df = pd.read_sql_query(query, conn, params=(limit,))
        conn.close()
        return df

    def clear_logs(self, source_type=None):
        """刪除分析紀錄表中的數據"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            if source_type:
                cursor.execute("DELETE FROM analysis_logs WHERE source_type = ?", (source_type,))
                print(f"DB Action: Deleted logs for source type: {source_type}")
            else:
                cursor.execute("DELETE FROM analysis_logs")
                cursor.execute("UPDATE sqlite_sequence SET seq = 0 WHERE name = 'analysis_logs'")
                print("DB Action: Deleted ALL analysis logs.")
            
            rows_deleted = cursor.rowcount
            conn.commit()
            conn.close()
            return rows_deleted
        except Exception as e:
            print(f"DB Error during deletion: {e}")
            return 0

    def get_logs_filtered(self, start_time, end_time, source_types=None):
        """基礎查詢：查詢指定時段和指定來源的 Log 數據"""
        if not source_types:
            source_types = ['live_stream', 'uploaded_video'] 

        conn = self.get_connection()
        source_placeholders = ','.join('?' for _ in source_types)
        
        query = f"""
            SELECT * FROM analysis_logs 
            WHERE 
                timestamp BETWEEN ? AND ? 
                AND source_type IN ({source_placeholders})
            ORDER BY timestamp DESC
        """
        
        params = [start_time, end_time] + source_types
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return df
        
    def get_logs_by_range(self, start_time, end_time, source_types=None):
        """查詢指定時段的數據"""
        return self.get_logs_filtered(start_time, end_time, source_types)

    def get_logs_by_date(self, target_date, source_types=None):
        """查詢特定某一整天的數據"""
        start_time = f"{target_date} 00:00:00"
        end_time = f"{target_date} 23:59:59"
        return self.get_logs_filtered(start_time, end_time, source_types)

    # ==========================================
    # Part 2: 總結紀錄功能 (Session Records)
    # ==========================================

    def save_session(self, mode, duration, nod, shake, emotion_dict, leftover_dict, insight):
        """儲存一次完整分析 Session 的結果"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            emotion_json = json.dumps(emotion_dict, ensure_ascii=False)
            leftover_json = json.dumps(leftover_dict, ensure_ascii=False)
            
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            cursor.execute('''
                INSERT INTO analysis_records 
                (timestamp, mode, duration_seconds, nod_count, shake_count, emotion_data, leftover_data, ai_insight)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (timestamp, mode, duration, nod, shake, emotion_json, leftover_json, insight))
            
            conn.commit()
            conn.close()
            print(f"✅ Session 資料已寫入資料庫: {timestamp}")
            return True
        except Exception as e:
            print(f"DB Session Error: {e}")
            return False

    def get_all_session_records(self):
        """讀取所有 Session 總結資料"""
        conn = self.get_connection()
        try:
            df = pd.read_sql_query("SELECT * FROM analysis_records ORDER BY timestamp DESC", conn)
        except Exception as e:
            print(f"Error reading session records: {e}")
            df = pd.DataFrame()
        finally:
            conn.close()
        return df

    # ==========================================
    # Part 3: 進階分析功能 (Advanced Analytics)
    # ==========================================

    def get_people_flow_trend(self, start_time, end_time, resample_rule='5min'):
        """[新增] 取得人流趨勢分析 (支援自訂時段)"""
        df = self.get_logs_filtered(start_time, end_time)
        
        if df.empty:
            return pd.DataFrame(columns=['timestamp', 'avg_people', 'max_people'])
            
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp')
        
        trend_df = df['people_count'].resample(resample_rule).agg(['mean', 'max']).fillna(0)
        trend_df.columns = ['avg_people', 'max_people']
        trend_df['avg_people'] = trend_df['avg_people'].round(1)
        
        return trend_df.reset_index()

    def get_hourly_busy_stats(self, date_str):
        """[新增] 取得某一天的「每小時繁忙程度」分析"""
        start_time = f"{date_str} 00:00:00"
        end_time = f"{date_str} 23:59:59"
        
        df = self.get_logs_filtered(start_time, end_time)
        
        if df.empty:
            hours = list(range(24))
            return pd.DataFrame({'hour': hours, 'avg_people': 0})
            
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        
        hourly_stats = df.groupby('hour')['people_count'].mean().reset_index()
        hourly_stats.columns = ['hour', 'avg_people']
        hourly_stats['avg_people'] = hourly_stats['avg_people'].round(1)
        
        all_hours = pd.DataFrame({'hour': range(24)})
        result = pd.merge(all_hours, hourly_stats, on='hour', how='left').fillna(0)
        
        return result

    def get_customer_groups_analysis(self, start_time, end_time, gap_minutes=3):
        """
        [翻桌/客組分析] (NEW)
        計算這段時間內「有幾組客人」。
        邏輯：若畫面中無人(people_count=0)的時間超過 gap_minutes，則視為上一組客人離席。
        """
        conn = self.get_connection()
        # 只撈取「live_stream」或「uploaded_video」的人流數據
        query = """
            SELECT timestamp, people_count 
            FROM analysis_logs 
            WHERE timestamp BETWEEN ? AND ? 
            AND source_type IN ('live_stream', 'uploaded_video')
            ORDER BY timestamp ASC
        """
        df = pd.read_sql_query(query, conn, params=(start_time, end_time))
        conn.close()

        if df.empty:
            return 0, pd.DataFrame()

        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 只保留「有人在場」的時刻來進行分組運算
        df_active = df[df['people_count'] > 0].copy()
        
        if df_active.empty:
            return 0, pd.DataFrame()

        # 計算與上一筆數據的時間差
        df_active['time_diff'] = df_active['timestamp'].diff()
        
        # 設定閾值 (gap_minutes)
        threshold = pd.Timedelta(minutes=gap_minutes)
        
        # 標記組別 ID：如果時間差 > 閾值，代表是新的一組
        df_active['group_id'] = (df_active['time_diff'] > threshold).cumsum().fillna(0)
        
        # 聚合計算每一組的資訊
        groups = df_active.groupby('group_id').agg(
            start_time=('timestamp', 'min'),
            end_time=('timestamp', 'max'),
            avg_people=('people_count', 'mean'),
            max_people=('people_count', 'max')
        ).reset_index(drop=True)
        
        # 計算停留時間 (分鐘)
        groups['duration_minutes'] = (groups['end_time'] - groups['start_time']).dt.total_seconds() / 60
        groups['duration_minutes'] = groups['duration_minutes'].round(1)
        groups['avg_people'] = groups['avg_people'].round(1)
        
        # 格式化時間顯示
        groups['start_time_str'] = groups['start_time'].dt.strftime('%H:%M:%S')
        groups['end_time_str'] = groups['end_time'].dt.strftime('%H:%M:%S')
        
        # 整理輸出欄位
        groups = groups[['start_time_str', 'end_time_str', 'duration_minutes', 'avg_people', 'max_people']]
        groups.columns = ['開始時間', '結束時間', '用餐時長(分)', '平均人數', '最大人數']

        total_groups = len(groups)
        
        return total_groups, groups
_db_instance = DatabaseManager()

# 2. 定義模組層級的 wrapper 函式，對應 ui/live_view.py 的呼叫
def save_session(mode, duration, nod, shake, emotion_dict, leftover_dict, insight):
    return _db_instance.save_session(mode, duration, nod, shake, emotion_dict, leftover_dict, insight)

# 3. 如果有其他函式也被外部直接呼叫，也要補上，例如：
def insert_log(source_type, people_count, emotions, food_detected):
    return _db_instance.insert_log(source_type, people_count, emotions, food_detected)