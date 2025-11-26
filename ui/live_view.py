# ui/live_view.py

import streamlit as st
import cv2
import time
from collections import Counter
from datetime import datetime

from core.live_analyzer import LiveAnalyzer
from services import database

def display(model_pack: dict, backend_config: dict):
    lcol, rcol = st.columns([3, 1])
    
    # --- Session 初始化 (確保變數存在) ---
    if "live_toggle_last_state" not in st.session_state: st.session_state.live_toggle_last_state = False
    if "analyzer" not in st.session_state: st.session_state.analyzer = None
    if "nod_count" not in st.session_state: st.session_state.nod_count = 0
    if "shake_count" not in st.session_state: st.session_state.shake_count = 0
    if "emotion_counter" not in st.session_state: st.session_state.emotion_counter = Counter()
    if "leftover_counter" not in st.session_state: st.session_state.leftover_counter = Counter()
    # ★ 修改預設文字，讓您知道 UI 有重整 ★
    if "last_plate_insight" not in st.session_state: st.session_state.last_plate_insight = "系統待機中..." 
    if "session_start_time" not in st.session_state: st.session_state.session_start_time = None
    if "last_display_emotion" not in st.session_state: st.session_state.last_display_emotion = "..."
    if "session_history" not in st.session_state: st.session_state.session_history = [] # 確保歷史紀錄變數存在

    with rcol:
        st.subheader("⚙️ 設定")
        analysis_mode = st.radio(
            "分析模式",
            ["🙂 顧客行為", "🍽️ 餐盤剩食"],
            index=1 # 預設選餐盤方便測試
        )

        opt_nod = False; opt_emote = False; opt_plate = False
        if analysis_mode == "🙂 顧客行為":
            st.info("偵測：點頭、搖頭、情緒 (DeepFace)")
            opt_nod = True; opt_emote = True
        else:
            st.info("偵測：餐盤剩食、VLM 深度洞察")
            opt_plate = True
            st.caption("💡 當 YOLO 偵測到食物時，會觸發 AI 分析。")
            
        analysis_options = { "opt_nod": opt_nod, "opt_emote": opt_emote, "opt_plate": opt_plate }

        # 切換模式時重置
        if "last_analysis_mode" not in st.session_state:
            st.session_state.last_analysis_mode = analysis_mode
        if st.session_state.last_analysis_mode != analysis_mode:
            st.session_state.last_analysis_mode = analysis_mode
            if st.session_state.analyzer:
                st.session_state.analyzer.stop()
                st.session_state.analyzer = None
                st.toast("模式已切換，請重新開啟鏡頭。", icon="🔄")

        st.divider()
        run_live = st.toggle("🔴 開啟鏡頭", value=False, key="live_toggle")
        
        st.divider()
        st.caption("即時數據監控")
        if analysis_mode == "🙂 顧客行為":
            col1, col2 = st.columns(2)
            stat_nod = col1.empty(); stat_shake = col2.empty()
            stat_emotion = st.empty()
            stat_nod.metric("點頭", 0); stat_shake.metric("搖頭", 0)
            stat_emotion.markdown("**當前情緒**: 待機中")
        else:
            stat_leftover = st.empty()
            stat_insight = st.empty()
            stat_leftover.markdown("**餐盤狀態**: 待機中")
            # 預設顯示狀態
            stat_insight.info(st.session_state.last_plate_insight)

    # --- Session 開始/結束處理 ---
    current_toggle_state = run_live
    last_toggle_state = st.session_state.live_toggle_last_state

    if current_toggle_state and not last_toggle_state:
        st.toast(f"Session 開始 ({analysis_mode})", icon="▶️")
        # 重置計數器
        st.session_state.nod_count = 0
        st.session_state.shake_count = 0
        st.session_state.emotion_counter = Counter()
        st.session_state.leftover_counter = Counter()
        st.session_state.last_plate_insight = "等待 AI 分析..." 
        st.session_state.session_start_time = datetime.now()
        st.session_state.last_display_emotion = "..."

    if not current_toggle_state and last_toggle_state:
        st.toast("分析結束，資料已存入資料庫。", icon="💾")
        end_time = datetime.now()
        start_time = st.session_state.session_start_time
        duration = (end_time - start_time).total_seconds() if start_time else 0
        
        final_insight = st.session_state.get("last_plate_insight", "")
        if not final_insight or "等待" in final_insight:
            final_insight = "無特殊 AI 洞察"

        # 存入資料庫
        database.save_session(
            mode=analysis_mode,
            duration=int(duration),
            nod=st.session_state.nod_count,
            shake=st.session_state.shake_count,
            emotion_dict=dict(st.session_state.emotion_counter),
            leftover_dict=dict(st.session_state.leftover_counter),
            insight=final_insight
        )

    st.session_state.live_toggle_last_state = current_toggle_state

    # --- 啟動 Analyzer ---
    if run_live and st.session_state.analyzer is None:
        st.session_state.analyzer = LiveAnalyzer(model_pack, [], analysis_options)
        st.session_state.analyzer.start()
    
    if not run_live and st.session_state.analyzer:
        st.session_state.analyzer.stop()
        st.session_state.analyzer = None

    # --- 畫面更新迴圈 ---
    with lcol:
        frame_slot = st.empty()

    if run_live and st.session_state.analyzer:
        while True:
            frame = st.session_state.analyzer.get_latest_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            result = st.session_state.analyzer.get_latest_analysis_result()
            
            # --- 處理分析結果 ---
            if result:
                if analysis_mode == "🙂 顧客行為":
                    if result.nod_event: st.session_state.nod_count += 1
                    if getattr(result, "shake_event", False): st.session_state.shake_count += 1
                    if result.emotion_event:
                        st.session_state.emotion_counter[result.emotion_event] += 1
                        st.session_state.last_display_emotion = result.emotion_event
                else:
                    if result.plate_event:
                        st.session_state.leftover_counter[result.plate_event] += 1
                    
                    # ★ 只要有任何訊息 (包含錯誤/處理中) 都更新 ★
                    if getattr(result, "plate_insight", None):
                        st.session_state.last_plate_insight = result.plate_insight

            # --- 繪圖與數據更新 ---
            display_info = result.display_info if result else {}
            
            if analysis_mode == "🙂 顧客行為":
                # 畫行為文字
                cv2.putText(frame, f"Nod: {st.session_state.nod_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                cv2.putText(frame, f"Shake: {st.session_state.shake_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                cv2.putText(frame, f"{st.session_state.last_display_emotion}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,0), 2)
                
                stat_nod.metric("點頭次數", st.session_state.nod_count)
                stat_shake.metric("搖頭次數", st.session_state.shake_count)
                stat_emotion.markdown(f"### 😐 {st.session_state.last_display_emotion}")

            else:
                # 餐盤模式
                
                # ★★★ 修正變數名稱：從 food_regions 改為 food_detections ★★★
                if "food_detections" in display_info and display_info["food_detections"]:
                    for box in display_info["food_detections"]:
                        # 格式是 {'xyxy': (x1,y1,x2,y2), 'label': 'xxx', 'conf': 0.9}
                        if isinstance(box, dict) and 'xyxy' in box:
                            x1, y1, x2, y2 = box['xyxy']
                            label = box['label']
                            conf = box['conf']
                            # 畫 YOLO 框 (綠色)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # 畫 OpenCV 餐盤圈圈
                if display_info.get("plate_label"): 
                    cv2.putText(frame, f"Leftover: {display_info['plate_label']}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
                if display_info.get("plate_circle"):
                    x, y, r = display_info["plate_circle"]
                    cv2.circle(frame, (x, y), r, (255, 0, 0), 2)
                
                # 更新側邊欄
                stat_leftover.markdown(f"### 🍽️ {dict(st.session_state.leftover_counter)}")
                
                # 顯示 VLM 洞察 (根據內容變色)
                txt = st.session_state.last_plate_insight
                if "錯誤" in txt or "API Key" in txt:
                    stat_insight.error(txt)
                elif "分析中" in txt:
                    stat_insight.warning(txt)
                elif "等待" in txt:
                    stat_insight.info(txt)
                else:
                    stat_insight.success(f"🤖 {txt}")

            frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
            time.sleep(0.03)
    else:
        frame_slot.info(f"當前模式：{analysis_mode}。請點擊「開啟鏡頭」開始分析。")

    # --- 歷史紀錄區 (維持您原本的樣子) ---
    with rcol:
        st.divider()
        

        for i, session_data in enumerate(reversed(st.session_state.session_history)):
            mode_str = session_data.get('mode', '混合模式')
            # 簡單防呆
            start_str = session_data.get('start_time', '未知時間')
            dur = session_data.get('duration_seconds', 0)
            
            expander = st.expander(
                f"**{mode_str}** ({dur}s)",
                expanded=(i == 0)
            )
            with expander:
                st.caption(f"時間: {start_str}")
                if "餐盤" not in mode_str:
                    st.write("📊 **行為數據**")
                    emotions = session_data.get('emotion_counter', {})
                    if emotions:
                        max_emotion = max(emotions, key=emotions.get)
                        st.write(f"- 主要情緒: {max_emotion}")
                    st.write(f"- 點頭: {session_data.get('nod_count', 0)} / 搖頭: {session_data.get('shake_count', 0)}")

                if "顧客" not in mode_str:
                    st.write("🍽️ **餐盤數據**")
                    lc = session_data.get('leftover_counter', {})
                    if lc:
                        st.write(f"- 統計: {lc}")
                    st.write(f"💡 **AI 洞察**: {session_data.get('insight', '無')}")