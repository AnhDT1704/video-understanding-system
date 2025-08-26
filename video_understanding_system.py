import google.generativeai as genai
import json
from typing import Dict, List, Optional
import re
import time
import tempfile
import os

class VideoUnderstandingSystem:
    """
    Hệ thống Video Understanding sử dụng Gemini API
    Chuyển đổi video dài thành kịch bản tường thuật ngắn gọn
    FIXED: Frame references chính xác theo nội dung video gốc
    """
    
    def __init__(self, api_key: str):
        """Khởi tạo hệ thống với API key"""
        genai.configure(api_key=api_key)
        self.supported_models = [
            "gemini-2.5-flash"
        ]
        
    def create_analysis_prompt(self, target_duration: int = 6) -> str:
        """
        Tạo prompt chi tiết cho việc phân tích video với frame references chính xác
        """
        # Tính toán chi tiết thời lượng cho từng cảnh
        scenes_count = min(5, max(3, target_duration // 1.2))
        time_per_scene = target_duration / scenes_count
    
        return f"""
Phân tích video này và tạo một kịch bản tường thuật sự kiện theo yêu cầu sau:

**KIỂM SOÁT THỜI LƯỢNG NGHIÊM NGẶT:**
🎯 **TỔNG THỜI LƯỢNG BẮT BUỘC: {target_duration} phút ({target_duration*60} giây)**
🎯 **KHÔNG ĐƯỢC VƯỢT QUÁ: {target_duration + 1} phút ({(target_duration + 1)*60} giây)**
🎯 **Số CẢNH TỐI ĐA: {scenes_count} cảnh**
🎯 **THỜI LƯỢNG TRUNG BÌNH MỖI CẢNH: {time_per_scene:.1f} phút**

**QUY TẮC THỜI LƯỢNG BẮT BUỘC:**
1. Timestamp cuối cùng PHẢI là [{target_duration-1}:{(60 - (target_duration-1)*60%60):02d} - {target_duration}:00] hoặc nhỏ hơn
2. Mỗi segment Voice-over dài 10-20 giây (không quá 25 giây)
3. Mỗi segment Hình ảnh chính dài 3-8 giây
4. Tổng số segments không quá {target_duration * 6} segments
5. KIỂM TRA: Timestamp cuối cùng <= {target_duration}:00

**YÊU CẦU BẮC BUỘC:**
1. Tóm tắt video thành kịch bản {target_duration} phút
2. Lời bình (voice-over) Sử dụng ngôi thứ 3 để tường thuật (như phóng viên đưa tin) ( Bắc Buộc )
3. BẮC BUỘC PHẢI sắp xếp tất cả các dòng theo thứ tự timestamp tăng dần ([MM:SS - MM:SS])
4. Chia thành các CẢNH (scenes) logic theo nội dung
5. Frame references PHẢI CHÍNH XÁC theo nội dung video gốc

**🔥 QUY TẮC QUAN TRỌNG VỀ FRAME REFERENCES:**

**TUYỆT ĐỐI KHÔNG được:**
- Copy timestamp từ kịch bản vào frame references
- Sắp xếp frame theo thứ tự timestamp kịch bản
- Dùng frame tự tưởng tượng hoặc ước đoán

**BẮT BUỘC PHẢI:**
- Quan sát CHÍNH XÁC video gốc để xác định thời điểm có cảnh được mô tả
- Frame references PHẢI là thời gian THỰC TẾ từ video gốc
- Mô tả "Hình ảnh chính" PHẢI khớp 100% với frame đó trong video
- Nếu mô tả "Tổng Bí thư phát biểu với vẻ tự tin", frame PHẢI là thời điểm thực tế có cảnh đó
- Nếu mô tả "Toàn cảnh hội trường", frame PHẢI là lúc camera quay toàn cảnh thực tế

**VÍ DỤ ĐÚNG:**
```
[0:00 - 0:05] Hình ảnh chính: Toàn cảnh hội trường lúc mở đầu (Frame từ: **0:00-0:03**)
[0:05 - 0:15] Hình ảnh chính: Cận cảnh Tổng Bí thư đang phát biểu (Frame từ: **12:15-12:25**)
[0:15 - 0:25] Hình ảnh chính: Các đại biểu lắng nghe (Frame từ: **18:45-18:52**)
```

**VÍ DỤ SAI (TUYỆT ĐỐI TRÁNH):**
```
[0:00 - 0:05] Hình ảnh chính: Toàn cảnh hội trường (Frame từ: **0:00-0:05**) ← SAI: Copy timestamp
[0:05 - 0:15] Hình ảnh chính: Cận cảnh phát biểu (Frame từ: **0:05-0:15**) ← SAI: Copy timestamp  
[0:15 - 0:25] Hình ảnh chính: Đại biểu nghe (Frame từ: **0:15-0:25**) ← SAI: Copy timestamp
```

**PHƯƠNG PHÁP XÁC ĐỊNH FRAME CHÍNH XÁC:**
1. Đọc mô tả "Hình ảnh chính"
2. Tìm trong video gốc thời điểm CHÍNH XÁC có cảnh đó
3. Ghi lại thời gian thực tế từ video gốc
4. Frame phải phản ánh đúng nội dung được mô tả

**FORMAT CHÍNH XÁC CẦN TUÂN THỦ:**
**KỊCH BẢN VIDEO ĐƯA TIN TÓM TẮT**
**SỰ KIỆN: [TÊN SỰ KIỆN]**
**Độ dài ước tính:** {target_duration} phút

**VÍ DỤ FORMAT MẪU:**  # Sửa ví dụ để frame logic, khác biệt rõ ràng
    **CẢNH X: [TÊN CẢNH MÔ TẢ NỘI DUNG]**

- **[MM:SS - MM:SS] Hình ảnh chính:** [Mô tả chi tiết những gì đang diễn ra trên màn hình] (Frame từ: **MM:SS-MM:SS**)

- **[MM:SS - MM:SS] Lời bình (Voice-over):** "[Nội dung tường thuật ngôi thứ 3]"

- **[MM:SS - MM:SS] Hình ảnh chính:** [Mô tả góc quay khác, cận cảnh, chi tiết] (Frame từ: **MM:SS-MM:SS**)

- **[MM:SS - MM:SS] Lời bình (Voice-over):** "[Tiếp tục nội dung tường thuật]"
...
# [Tiếp tục ví dụ tương tự cho các cảnh khác, với frame tăng dần theo video gốc, không theo timestamp kịch bản]

**WORKFLOW PHÂN TÍCH:**
1. XEM TOÀN BỘ VIDEO để hiểu nội dung và cấu trúc
2. XÁC ĐỊNH các cảnh quan trọng và thời điểm xuất hiện trong video gốc
3. TẠO KỊCH BẢN {target_duration} phút với timestamp mới
4. GẮN FRAME REFERENCES chính xác từ video gốc cho mỗi "Hình ảnh chính"
5. KIỂM TRA frame có khớp với mô tả không

**LƯU Ý:**
- Chỉ sử dụng timestamp thực tế từ video
- Frame references PHẢI dựa trên nội dung video thực tế
- Timestamp [MM:SS - MM:SS] là cho kịch bản mới (tổng {target_duration} phút)
- Frame references là thời gian CHÍNH XÁC từ video gốc
- Mô tả hình ảnh PHẢI khớp 100% với frame đó

Hãy phân tích video và tạo kịch bản theo format trên một cách chính xác, đặc biệt chú ý đến việc xác định frame references chính xác.
"""

    def upload_video_to_gemini(self, video_file_path: str, display_name: str = "uploaded_video") -> str:
        """
        Upload video file lên Gemini và trả về file URI
        """
        try:
            print(f"📤 Đang upload video: {display_name}")
            
            # Upload file lên Gemini
            video_file = genai.upload_file(
                path=video_file_path,
                display_name=display_name
            )
            
            print(f"✅ Upload thành công. File URI: {video_file.uri}")
            
            # Đợi file được xử lý
            print("⏳ Đang xử lý video...")
            while video_file.state.name == "PROCESSING":
                time.sleep(2)
                video_file = genai.get_file(video_file.name)
            
            if video_file.state.name == "FAILED":
                raise Exception(f"Video processing failed: {video_file.state}")
                
            print("✅ Video đã được xử lý xong")
            return video_file.uri
            
        except Exception as e:
            raise Exception(f"Lỗi khi upload video: {str(e)}")

    def analyze_video_file(self, 
                          video_file_path: str,
                          target_duration: int = 6,
                          model: str = "gemini-2.5-flash",
                          display_name: str = "uploaded_video") -> Dict:
        """
        Phân tích video file và tạo kịch bản với frame references chính xác
        """
        try:
            print(f"🎥 Bắt đầu phân tích video file: {display_name}")
            print(f"📊 Target duration: {target_duration} phút")
            print(f"🤖 Model: {model}")
            
            # Upload video lên Gemini
            video_uri = self.upload_video_to_gemini(video_file_path, display_name)
            
            # Tạo prompt với hướng dẫn frame references chính xác
            prompt = self.create_analysis_prompt(target_duration)
            
            # Tạo model
            model_instance = genai.GenerativeModel(model)
            
            print("📄 Đang phân tích video với Gemini API...")
            print("🔍 Đặc biệt chú ý: Frame references sẽ được trích chính xác từ video gốc")
            
            # Gọi API với video file
            response = model_instance.generate_content([
                prompt,
                genai.get_file(video_uri.split('/')[-1])
            ])
            
            # Xử lý kết quả
            script_content = response.text
            
            # Validate frame references
            validation = self.validate_frame_references(script_content)
            
            return {
                "success": True,
                "script": script_content,
                "frame_validation": validation,
                "metadata": {
                    "video_file": display_name,
                    "video_uri": video_uri,
                    "target_duration": target_duration,
                    "model_used": model,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "video_file": display_name
            }

    def validate_frame_references(self, script: str) -> Dict:
        """
        Kiểm tra tính chính xác của frame references
        """
        try:
            # Tìm tất cả timestamp kịch bản và frame references
            script_timestamps = re.findall(r'\[(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})\]', script)
            frame_refs = re.findall(r'Frame từ:\s*\*\*(\d{1,2}:\d{2})-(\d{1,2}:\d{2})\*\*', script)
            
            issues = []
            
            # Kiểm tra frame references có bị copy từ timestamp không
            for i, (script_time, frame_time) in enumerate(zip(script_timestamps, frame_refs)):
                script_start, script_end = script_time
                frame_start, frame_end = frame_time
                
                if script_start == frame_start and script_end == frame_end:
                    issues.append(f"Frame reference {i+1} có thể bị copy từ timestamp kịch bản: {script_start}-{script_end}")
            
            return {
                "total_script_segments": len(script_timestamps),
                "total_frame_references": len(frame_refs),
                "potential_issues": issues,
                "validation_passed": len(issues) == 0
            }
            
        except Exception as e:
            return {"error": str(e)}

    def refine_frame_references(self, original_script: str) -> Dict:
        """
        Tinh chỉnh frame references để đảm bảo chính xác
        """
        try:
            refine_prompt = f"""
NHIỆM VỤ: Sửa lại frame references trong kịch bản để đảm bảo chính xác 100%

**NGUYÊN TẮC QUAN TRỌNG:**
1. Frame references PHẢI là thời gian THỰC TẾ từ video gốc
2. TUYỆT ĐỐI KHÔNG được copy timestamp từ kịch bản
3. Mỗi frame phải khớp chính xác với nội dung "Hình ảnh chính" mô tả
4. Quan sát video để xác định thời điểm thực tế có cảnh được mô tả

**VÍ DỤ CHÍNH XÁC:**
- Nếu mô tả "Toàn cảnh hội trường mở đầu" → Frame từ thời điểm đầu video thực tế
- Nếu mô tả "Cận cảnh Tổng Bí thư phát biểu" → Frame từ thời điểm thực tế trong video có cảnh này
- Nếu mô tả "Đại biểu vỗ tay" → Frame từ thời điểm cuối video thực tế

**KỊCH BẢN CẦN SỬA:**
{original_script}

**YÊU CẦU OUTPUT:**
- Giữ nguyên tất cả timestamp [MM:SS - MM:SS] của kịch bản
- CHỈ sửa frame references (Frame từ: **MM:SS-MM:SS**)  
- Frame references phải phản ánh thời gian thực tế từ video gốc
- Đảm bảo mô tả hình ảnh khớp với frame time

Hãy trả về kịch bản đã được sửa frame references chính xác.
"""
            
            print("🔧 Đang tinh chỉnh frame references...")
            model = genai.GenerativeModel("gemini-2.5-flash")
            response = model.generate_content(refine_prompt)
            
            return {
                "success": True,
                "refined_script": response.text,
                "original_length": len(original_script),
                "refined_length": len(response.text)
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def extract_timeline_info(self, script: str) -> Dict:
        """
        Trích xuất thông tin timeline từ kịch bản
        """
        try:
            # Tìm tất cả timestamp
            timestamps = re.findall(r'\[(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})\]', script)
            frame_refs = re.findall(r'Frame từ:\s*\*\*(\d{1,2}:\d{2})-(\d{1,2}:\d{2})\*\*', script)
            
            # Tìm các cảnh
            scenes = re.findall(r'CẢNH\s+(\d+):\s*([^\n]+)', script)
            
            def time_to_seconds(time_str):
                """Chuyển MM:SS thành giây"""
                minutes, seconds = map(int, time_str.split(':'))
                return minutes * 60 + seconds
            
            timeline_info = {
                "total_scenes": len(scenes),
                "scenes": [{"scene_number": num, "title": title.strip()} for num, title in scenes],
                "script_timestamps": [
                    {
                        "start": start,
                        "end": end,
                        "start_seconds": time_to_seconds(start),
                        "end_seconds": time_to_seconds(end),
                        "duration": time_to_seconds(end) - time_to_seconds(start)
                    }
                    for start, end in timestamps
                ],
                "frame_references": [
                    {
                        "start": start,
                        "end": end,
                        "start_seconds": time_to_seconds(start),
                        "end_seconds": time_to_seconds(end)
                    }
                    for start, end in frame_refs
                ],
                "total_script_duration": max([time_to_seconds(end) for _, end in timestamps]) if timestamps else 0,
                "frame_reference_analysis": self._analyze_frame_distribution(frame_refs)
            }
            
            return timeline_info
            
        except Exception as e:
            return {"error": str(e)}
    
    def _analyze_frame_distribution(self, frame_refs):
        """Phân tích sự phân bố của frame references"""
        if not frame_refs:
            return {}
            
        def time_to_seconds(time_str):
            minutes, seconds = map(int, time_str.split(':'))
            return minutes * 60 + seconds
        
        frame_times = [time_to_seconds(start) for start, _ in frame_refs]
        
        return {
            "earliest_frame": min(frame_times),
            "latest_frame": max(frame_times),
            "total_span_seconds": max(frame_times) - min(frame_times),
            "frame_count": len(frame_refs),
            "average_frame_time": sum(frame_times) / len(frame_times)
        }

    def validate_script_format(self, script: str) -> Dict:
        """
        Kiểm tra format của kịch bản có đúng chuẩn mẫu không
        """
        checks = {
            "has_scenes": bool(re.search(r'CẢNH\s+\d+:', script)),
            "has_timestamps": bool(re.search(r'\[\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\]', script)),
            "has_main_images_only": bool(re.search(r'Hình ảnh chính:', script)) and not bool(re.search(r'Hình ảnh phụ:', script)),
            "has_voiceover": bool(re.search(r'Lời bình \(Voice-over\):', script)),
            "has_frame_refs": bool(re.search(r'Frame từ:', script)),
            "proper_bullet_format": bool(re.search(r'- \*\*\[', script)),
            "frame_refs_not_copied": self._check_frame_copying(script)
        }
        
        # Đếm số lượng elements
        scene_count = len(re.findall(r'CẢNH\s+\d+:', script))
        timestamp_count = len(re.findall(r'\[\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\]', script))
        main_image_count = len(re.findall(r'Hình ảnh chính:', script))
        sub_image_count = len(re.findall(r'Hình ảnh phụ:', script))
        
        checks["scene_count"] = scene_count
        checks["timestamp_count"] = timestamp_count
        checks["main_image_count"] = main_image_count
        checks["sub_image_count"] = sub_image_count
        checks["format_compliance"] = sub_image_count == 0
        checks["all_checks_passed"] = all([
            checks["has_scenes"],
            checks["has_timestamps"], 
            checks["has_main_images_only"],
            checks["has_voiceover"],
            checks["has_frame_refs"],
            checks["proper_bullet_format"],
            checks["frame_refs_not_copied"]
        ])
        
        return checks
    
    def _check_frame_copying(self, script: str) -> bool:
        """Kiểm tra frame references có bị copy từ timestamp không"""
        try:
            script_timestamps = re.findall(r'\[(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})\]', script)
            frame_refs = re.findall(r'Frame từ:\s*\*\*(\d{1,2}:\d{2})-(\d{1,2}:\d{2})\*\*', script)
            
            copied_count = 0
            for script_time, frame_time in zip(script_timestamps, frame_refs):
                if script_time == frame_time:
                    copied_count += 1
            
            # Nếu hơn 50% bị copy thì coi như có vấn đề
            return copied_count < len(script_timestamps) * 0.5
            
        except:
            return False