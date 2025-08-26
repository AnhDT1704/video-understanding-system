import streamlit as st
import tempfile
import os
import json
from video_understanding_system import VideoUnderstandingSystem

# Cấu hình trang
st.set_page_config(
    page_title="Video Understanding System", 
    page_icon="🎥",
    layout="wide"
)

# Header
st.title("🎥 Video Understanding System")
st.subheader("Chuyển đổi video thành kịch bản tường thuật")

# Sidebar cho cấu hình
st.sidebar.header("⚙️ Cấu hình")

# Nhập API Key
api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Nhập API key của Google Gemini")

if not api_key:
    st.warning("⚠️ Vui lòng nhập Gemini API Key trong sidebar để bắt đầu!")
    st.stop()

# Khởi tạo system
try:
    video_system = VideoUnderstandingSystem(api_key)
    st.sidebar.success("✅ Đã kết nối với Gemini API")
except Exception as e:
    st.sidebar.error(f"❌ Lỗi kết nối API: {str(e)}")
    st.stop()

# Cấu hình phân tích
target_duration = st.sidebar.slider("Thời lượng kịch bản (phút)", 5, 15, 6)
model_choice = st.sidebar.selectbox("Model Gemini", ["gemini-2.5-flash"])

# Tab chính
tab1, tab3 = st.tabs(["📁 Upload Video", "📊 Thông tin Timeline"])

# Tab 1: Upload và phân tích video
with tab1:
    st.header("Upload và phân tích video")
    
    # Upload file
    uploaded_file = st.file_uploader(
        "Chọn file video", 
        type=['mp4', 'avi', 'mov', 'mkv', 'webm'],
        help="Hỗ trợ các định dạng: MP4, AVI, MOV, MKV, WEBM"
    )
    
    # Đã xóa phần nhập URL video, chỉ cho phép upload file
    
    # Tên hiển thị
    display_name = st.text_input("Tên hiển thị (tùy chọn)", value="video_analysis")
    
    # Nút phân tích
    col1, col2 = st.columns([1, 4])

    with col1:
        analyze_button = st.button("🎬 Phân tích Video", type="primary")

    with col2:
        if st.session_state.get('analyzing', False):
            st.info("⏳ Đang phân tích video... Vui lòng đợi!")

    # Xử lý phân tích
    if analyze_button:
        if not uploaded_file:
            st.error("❌ Vui lòng upload file video!")
        else:
            st.session_state['analyzing'] = True
            with st.spinner('Đang phân tích video...'):
                try:
                    # Lưu file tạm
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_path = tmp_file.name
                    # Phân tích video file
                    result = video_system.analyze_video_file(
                        video_file_path=tmp_path,
                        target_duration=target_duration,
                        model=model_choice,
                        display_name=display_name or uploaded_file.name
                    )
                    # Xóa file tạm
                    os.unlink(tmp_path)
                    # Lưu kết quả vào session
                    st.session_state['analysis_result'] = result
                    st.session_state['analyzing'] = False
                except Exception as e:
                    st.error(f"❌ Lỗi khi phân tích video: {str(e)}")
                    st.session_state['analyzing'] = False
    
    # Hiển thị kết quả
    if 'analysis_result' in st.session_state:
        result = st.session_state['analysis_result']
        
        if result['success']:
            st.success("✅ Phân tích video thành công!")
            
            # Thông tin metadata
            with st.expander("📋 Thông tin phân tích"):
                metadata = result['metadata']
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Thời lượng kịch bản:** {metadata['target_duration']} phút")
                    st.write(f"**Model sử dụng:** {metadata['model_used']}")
                with col2:
                    st.write(f"**Thời gian tạo:** {metadata['generated_at']}")
                    if 'video_file' in metadata:
                        st.write(f"**File:** {metadata['video_file']}")
            
            # Kết quả kịch bản - hiển thị trực tiếp từ model
            st.subheader("📝 Kịch bản được tạo:")
            st.text_area(
                "Kết quả",
                value=result['script'],
                height=600,
                key="script_output"
            )
            
            # Nút download
            st.download_button(
                label="💾 Tải xuống kịch bản",
                data=result['script'],
                file_name=f"script_{display_name}_{metadata['generated_at'].replace(' ', '_').replace(':', '-')}.txt",
                mime="text/plain"
            )
            
        else:
            st.error(f"❌ Lỗi phân tích: {result['error']}")


# Tab 3: Thông tin Timeline
with tab3:
    st.header("📊 Thông tin Timeline")
    
    # Chọn kịch bản để phân tích
    script_to_analyze = None
    if 'refined_result' in st.session_state:
        script_to_analyze = st.session_state['refined_result']['refined_script']
    elif 'analysis_result' in st.session_state and st.session_state['analysis_result']['success']:
        script_to_analyze = st.session_state['analysis_result']['script']

    if script_to_analyze:
        # Trích xuất thông tin timeline
        timeline_info = video_system.extract_timeline_info(script_to_analyze)
        if 'error' not in timeline_info:
            # Thông tin tổng quan
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Tổng số cảnh", timeline_info.get('total_scenes', 0))
            with col2:
                st.metric("Số timestamp", len(timeline_info.get('timestamps', [])))

            # Danh sách cảnh
            if timeline_info.get('scenes', []):
                st.subheader("🎬 Danh sách cảnh")
                for scene in timeline_info.get('scenes', []):
                    st.write(f"**Cảnh {scene.get('scene_number', '')}:** {scene.get('title', '')}")

            # Timeline chi tiết
            if timeline_info.get('timestamps', []):
                st.subheader("⏱️ Timeline chi tiết")
                for i, ts in enumerate(timeline_info.get('timestamps', []), 1):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write(f"**#{i}** {ts.get('start', '')} - {ts.get('end', '')}")
                    with col2:
                        st.write(f"Thời lượng: {ts.get('duration', 0)}s")
                    with col3:
                        st.progress(ts.get('duration', 0) / max(30, timeline_info.get('total_script_duration', 1)))

            # ...đã xóa phần kiểm tra format kịch bản theo yêu cầu...
        else:
            st.error(f"❌ Lỗi phân tích timeline: {timeline_info.get('error', 'Không xác định')}")
    else:
        st.warning("⚠️ Vui lòng phân tích video trước để xem thông tin timeline")

# Footer
st.markdown("---")
st.markdown("🎥 **Video Understanding System** - Powered by Google Gemini AI")