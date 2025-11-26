import streamlit as st
import pandas as pd
import json
import asyncio
import datetime
import ast
from collections import Counter
from services.database import DatabaseManager

def display(client):
    st.header("📈 營運數據儀表板")
    st.caption("整合即時人流監控、客組分析與歷史營運數據")

    db = DatabaseManager()

    # ==========================================
    # 1. 全局篩選器 (Sidebar 或 頂部)
    # ==========================================
    with st.container(border=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            default_date = datetime.date.today()
            selected_date = st.date_input("📅 選擇日期", value=default_date)
            
        with col2:
            time_range_option = st.radio(
                "🕒 查詢時段",
                ["全日 (00:00 - 23:59)", "自訂時段"],
                index=0,
                horizontal=True
            )

        with col3:
            source_option = st.selectbox(
                "📹 數據來源",
                ["統整 (即時+影片)", "即時鏡頭分析", "影片離線分析"],
                index=0
            )

        # 處理時間區間邏輯
        date_str = selected_date.strftime("%Y-%m-%d")
        if time_range_option.startswith("全日"):
            start_dt_str = f"{date_str} 00:00:00"
            end_dt_str = f"{date_str} 23:59:59"
        else:
            col_start, col_end = st.columns(2)
            with col_start:
                s_time = st.time_input("開始", datetime.time(9, 0))
            with col_end:
                e_time = st.time_input("結束", datetime.time(21, 0))
            start_dt_str = f"{date_str} {s_time.strftime('%H:%M:%S')}"
            end_dt_str = f"{date_str} {e_time.strftime('%H:%M:%S')}"

    # ==========================================
    # 2. 數據獲取 (Data Fetching)
    # ==========================================
    
    # A. 準備來源過濾
    if source_option == "即時鏡頭分析":
        selected_sources = ['live_stream', 'live_session_summary']
    elif source_option == "影片離線分析":
        selected_sources = ['uploaded_video']
    else:
        selected_sources = ['live_stream', 'live_session_summary', 'uploaded_video']

    # B. 查詢 Log 數據 (用於人流、情緒細節)
    df_logs = db.get_logs_by_range(start_dt_str, end_dt_str, source_types=selected_sources)
    
    # C. 查詢 客組/翻桌數據 (使用新功能)
    num_groups, groups_df = db.get_customer_groups_analysis(start_dt_str, end_dt_str, gap_minutes=0.6)

    # D. 查詢 Session 紀錄 (用於 KPI、點頭搖頭、剩食)
    # 注意：這裡讀取的是所有紀錄，我們需要在 Python 端過濾時間
    df_sessions_all = db.get_all_session_records()
    df_sessions = pd.DataFrame()
    
    if not df_sessions_all.empty:
        df_sessions_all['timestamp'] = pd.to_datetime(df_sessions_all['timestamp'])
        mask = (df_sessions_all['timestamp'] >= pd.to_datetime(start_dt_str)) & \
               (df_sessions_all['timestamp'] <= pd.to_datetime(end_dt_str))
        df_sessions = df_sessions_all.loc[mask].copy()

    # 若完全無資料
    if df_logs.empty and df_sessions.empty and num_groups == 0:
        st.warning(f"⚠️ {start_dt_str} 至 {end_dt_str} 期間沒有找到相關數據。")
        return

    st.success(f"✅ 查詢完成：Log 紀錄 {len(df_logs)} 筆 | Session 報告 {len(df_sessions)} 份 | 識別客組 {num_groups} 組")

    # ==========================================
    # 3. 分頁顯示內容
    # ==========================================
    tab1, tab2, tab3, tab4 = st.tabs(["👥 人流與翻桌率", "📊 營運成效 KPI", "🍽️ 餐盤洞察", "🤖 AI 總結報告"])

    # --- TAB 1: 人流與翻桌率 (新功能) ---
    with tab1:
        st.subheader("人流趨勢與客組分析")
        
        c1, c2, c3 = st.columns(3)
        # 計算平均人數
        avg_ppl = 0
        if not df_logs.empty:
            valid_ppl = df_logs[df_logs['people_count'] > 0]['people_count']
            if not valid_ppl.empty:
                avg_ppl = valid_ppl.mean()

        c1.metric("總客組數 (翻桌)", f"{num_groups} 組", help="判定標準：間隔 3 分鐘以上無人")
        c2.metric("平均每組人數", f"{avg_ppl:.1f} 人")
        c3.metric("總 Session 數", len(df_sessions), help="手動觸發分析並儲存的次數")

        # 1. 人流趨勢圖
        st.markdown("##### 📈 時段人流變化")
        if not df_logs.empty:
            df_chart = df_logs.copy()
            df_chart['timestamp'] = pd.to_datetime(df_chart['timestamp'])
            df_chart = df_chart.set_index('timestamp')
            # 重取樣：每 5 分鐘取最大值，圖表較平滑
            flow_data = df_chart['people_count'].resample('5T').max().fillna(0)
            st.line_chart(flow_data, use_container_width=True)
        else:
            st.info("無人流數據可繪製圖表")

        # 2. 客組清單
        if num_groups > 0:
            with st.expander("📋 查看詳細客組清單 (點擊展開)", expanded=False):
                st.dataframe(groups_df, use_container_width=True, hide_index=True)

    # --- TAB 2: 營運成效 KPI (整合舊功能) ---
    with tab2:
        st.subheader("顧客情緒與行為分析")

        # 1. KPI 指標
        total_nods = df_sessions['nod_count'].sum() if not df_sessions.empty else 0
        total_shakes = df_sessions['shake_count'].sum() if not df_sessions.empty else 0
        
        # 計算剩食率
        waste_count = 0
        if not df_sessions.empty:
            for _, row in df_sessions.iterrows():
                try:
                    data = json.loads(row['leftover_data'])
                    # 假設邏輯：如果有紀錄且非空，或特定條件
                    if data and len(data) > 0: 
                        waste_count += 1
                except:
                    pass
        waste_rate = (waste_count / len(df_sessions) * 100) if not df_sessions.empty else 0

        k1, k2, k3 = st.columns(3)
        k1.metric("😊 總點頭 (滿意)", int(total_nods))
        k2.metric("😟 總搖頭 (不滿)", int(total_shakes))
        k3.metric("⚠️ 剩食場次比例", f"{waste_rate:.1f}%")

        st.divider()

        # 2. 情緒分佈圖 (來自 Log 詳細數據)
        st.markdown("##### 😊 顧客情緒分佈 (詳細)")
        df_emotions = df_logs[df_logs['source_type'].isin(['live_session_summary', 'uploaded_video'])]
        # 如果沒有 summary，退而求其次用 live_stream (較雜)
        if df_emotions.empty:
            df_emotions = df_logs[df_logs['source_type'] == 'live_stream']

        if not df_emotions.empty:
            try:
                all_emotions = Counter()
                for e_str in df_emotions['emotions']:
                    try:
                        e_dict = ast.literal_eval(e_str)
                        if isinstance(e_dict, dict):
                            for k, v in e_dict.items():
                                if k != 'Meal_Status' and isinstance(v, (int, float)):
                                    all_emotions[k] += int(v) if v > 1 else 1
                    except:
                        continue
                
                if all_emotions:
                    e_df = pd.DataFrame(all_emotions.items(), columns=['情緒', '強度/次數']).sort_values('強度/次數', ascending=False)
                    st.bar_chart(e_df.set_index('情緒'), color="#FF6C6C")
            except Exception as e:
                st.error(f"情緒解析錯誤: {e}")
        else:
            st.info("尚無情緒數據")

    # --- TAB 3: 餐盤洞察 (舊功能) ---
    with tab3:
        st.subheader("🍽️ 餐盤剩食 AI 洞察")
        
        if not df_sessions.empty:
            # 篩選有 AI 洞察的紀錄
            insight_df = df_sessions[df_sessions['ai_insight'].notna() & (df_sessions['ai_insight'] != "")]
            
            if not insight_df.empty:
                for _, row in insight_df.iterrows():
                    ts_str = row['timestamp'].strftime('%H:%M')
                    with st.expander(f"🕒 {ts_str} - {row['mode']} 模式洞察"):
                        st.write(row['ai_insight'])
                        # 嘗試顯示剩食數據
                        try:
                            l_data = json.loads(row['leftover_data'])
                            if l_data:
                                st.caption(f"數據紀錄: {l_data}")
                        except:
                            pass
            else:
                st.info("此時段內無 AI 文字洞察紀錄。")
        else:
            st.info("此時段無 Session 紀錄。")

    # --- TAB 4: AI 報告 (LLM) ---
    with tab4:
        st.subheader("🤖 AI 營運總結報告")
        st.caption("讓 AI 幫你總結這段時間的營運狀況")

        if st.button("✨ 生成本時段分析報告", use_container_width=True):
            if num_groups == 0 and df_sessions.empty:
                st.error("數據不足，無法生成報告")
            else:
                with st.spinner("AI 正在閱讀資料並撰寫報告中..."):
                    # 準備數據摘要
                    summary_stats = {
                        "analysis_period": f"{start_dt_str} to {end_dt_str}",
                        "total_customer_groups": num_groups,
                        "avg_people_per_group": f"{avg_ppl:.1f}",
                        "total_nods": int(total_nods),
                        "total_shakes": int(total_shakes),
                        "waste_rate": f"{waste_rate:.1f}%",
                        "recent_insights": df_sessions['ai_insight'].head(3).tolist() if not df_sessions.empty else []
                    }
                    
                    prompt = f"""
                    你是一家餐廳的專業營運顧問。請根據以下系統收集的數據，撰寫一份簡短有力的「營運分析簡報」。

                    數據摘要：
                    {json.dumps(summary_stats, ensure_ascii=False)}

                    請包含以下部分：
                    1. **客流與翻桌狀況**：分析來客組數與人數。
                    2. **顧客體驗**：根據點頭/搖頭數據評估滿意度。
                    3. **營運建議**：針對數據給出 2-3 個具體建議。
                    """
                    
                    async def run_report():
                        try:
                            resp = await client.chat.completions.create(
                                model="gpt-4o-mini",
                                messages=[{"role": "user", "content": prompt}]
                            )
                            return resp.choices[0].message.content
                        except Exception as e:
                            return f"生成失敗: {e}"

                    report = asyncio.run(run_report())
                    st.markdown(report)