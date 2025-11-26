# app.py

import streamlit as st
import config
from services import llm_handler, vision_analysis as va
from services.detectors import BodyEmotionDetector
from services.analyzer import EmotionSatisfactionAnalyzer
from services import database  # [NEW] 導入資料庫服務
from ui import live_view, video_view, dashboard_view, login_view
from utils import state_manager
from services.database import DatabaseManager

# --- 1. 頁面設定 ---
st.set_page_config(
    page_title="DineSence 顧客分析平台",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="collapsed" # 預設收起側邊欄
)

# --- 2. 初始化資源 ---
@st.cache_resource
def load_models():
    db = DatabaseManager() # [NEW] 初始化資料庫
    openai_client = llm_handler.get_openai_client(config.OPENAI_API_KEY)
    pose_detector = va.get_pose_detector()
    face_detector = va.get_face_detector()
    _ = va.get_food_model() if hasattr(va, 'get_food_model') else None
    body_emotion_detector = BodyEmotionDetector()
    emotion_analyzer = EmotionSatisfactionAnalyzer()
    return openai_client, pose_detector, face_detector, body_emotion_detector, emotion_analyzer

state_manager.initialize_state()
client, pose_detector, face_detector, body_emotion_detector, emotion_analyzer = load_models()

st.session_state.setdefault('emotion_analyzer', emotion_analyzer)
st.session_state.setdefault('body_emotion_detector', body_emotion_detector)

# --- 3. 登入閘門 ---
if not st.session_state.auth:
    login_view.display()
    st.stop()

# --- 4. [MODIFIED] 後端預設配置 (原本在側邊欄的設定) ---
# 這些現在變成了「系統預設值」，使用者在前端看不到，未來可做成 Admin 後台
BACKEND_CONFIG = {
    "store_type": "自助式餐廳 (Buffet)", 
    "tone": "專業客觀",
    "tips_style": "營運流程優化",
    # 菜單現在主要用於後端分析參考，即時分析暫時不依賴它
    "menu_items": ["熱門主食", "季節蔬菜", "甜點區", "飲料區"] 
}

model_pack = {
    "client": client,
    "pose_detector": pose_detector,
    "face_detector": face_detector
}

# --- 5. 主頁面 UI ---
st.title("🍽️ DineSence 顧客分析平台")

if not client:
    st.error("⚠️ 偵測不到 OpenAI API 金鑰！請檢查 .env 檔案。")
else:
    tab_live, tab_video, tab_dashboard = st.tabs([
        "🟢 即時鏡頭分析", 
        "🎞️ 影片離線分析",
        "📈 本月數據儀表板"
    ])

    with tab_live:
        # [MODIFIED] 不再傳遞 menu_items 和 preferences，這在 view 內部處理或用預設值
        live_view.display(model_pack, BACKEND_CONFIG)

    with tab_video:
        video_view.display(client, BACKEND_CONFIG["menu_items"], BACKEND_CONFIG)
        
    with tab_dashboard:
        # [MODIFIED] 傳入 client 以便儀表板使用 LLM
        dashboard_view.display(client)