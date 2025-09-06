import cv2
import tkinter as tk
from tkinter import filedialog
import collections
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import arabic_reshaper
from bidi.algorithm import get_display

root = tk.Tk()
root.withdraw()

# ----------------- Load YOLOv8 Classification Model -----------------
model_path = "model\\best.pt"  
model = YOLO(model_path)

# Haarcascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ----------------- Islamic Dua Knowledge Base -----------------
duas_knowledge = {
    "happy": [
        "Says: Alhamdulillah (All praise is due to Allah).",
        "In Arabic: اللّهُمَّ لكَ الحمدُ كما ينبغي لجلالِ وجهِكَ وعظيمِ سلطانك."
    ],
    "sad": [
        "Recite Surah Ad-Duha for comfort.",
        "\n In Arabic: اللَّهُمَّ اجعلني من الذين إذا حَزِنوا قالوا: إنا لله وإنا إليه راجعون."
    ],
    "angry": [
        "(I seek refuge in Allah from Shaytan). Prophet ﷺ said: 'If you are angry, sit down; if anger continues, lie down.'",
        "\n             In Arabic: أعوذ بالله من الشيطان الرجيم"
    ],
    "fear": [
        "Recite Ayat-ul-Kursi.(Allah is sufficient for us, and He is the Best Disposer of affairs).",
        "\n       In Arabic: حَسْبُنَا اللَّهُ وَنِعْمَ الْوَكِيلُ"
    ],
    "neutral": [
        "Keep calm with Dhikr: SubhanAllah, Alhamdulillah, Allahu Akbar.",
        "\nIn Arabic: اللَّهُمَّ اجعل قلبي عامرًا بذِكرِك."
    ],
    "surprise": [
        "Say: (What Allah has willed)",
        "\n In Arabic: اللَّهُمَّ بَارِكْ هذا الأمر. مَا شَاءَ اللَّهُ"
    ],
    "disgust": [
        "Seek purity: Recite Surah Al-Fatiha.",
        "\n In Arabic: اللهم طهر قلبي وحصّن فرجي."
    ]
}

# ----------------- Utility to Wrap Text -----------------
def draw_wrapped_text(img, text, font, scale, color, thickness, max_width, start_pos=(10, 30), bg_color=(50, 50, 50), padding=5):
    words = text.split(" ")
    lines = []
    current_line = ""

    for word in words:
        test_line = current_line + " " + word if current_line else word
        (w, h), _ = cv2.getTextSize(test_line, font, scale, thickness)
        if w <= max_width:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)

    x, y = start_pos
    for line in lines:
        (w, h), baseline = cv2.getTextSize(line, font, scale, thickness)
        cv2.rectangle(img, (x - padding, y - h - padding), (x + w + padding, y + baseline + padding), bg_color, -1)
        cv2.putText(img, line, (x, y), font, scale, color, thickness)
        y += h + baseline + 10  

    return img

# ----------------- Utility: Draw Arabic Text -----------------
def draw_arabic_text(img, text, pos=(50, 50), font_path="arial.ttf", font_size=22, color=(0, 255, 200), bg_color=(50, 50, 0)):
    reshaped_text = arabic_reshaper.reshape(text)      
    bidi_text = get_display(reshaped_text)            
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = ImageFont.truetype(font_path, font_size)
    draw.text(pos, bidi_text, font=font, fill=color, stroke_width=0.5, stroke_fill=bg_color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# ----------------- Dua Generator -----------------
def generate_dua(emotion: str):
    return duas_knowledge.get(emotion, ["Remember Allah in every state."])

# ----------------- Emotion Classification -----------------
def classify_emotion(face_roi):
    results = model(face_roi, verbose=False)
    probs = results[0].probs 
    class_id = int(probs.top1)
    confidence = float(probs.top1conf) * 100
    label = model.names[class_id]

    # Get all emotion percentages
    all_emotions = {model.names[i]: float(probs.data[i]) * 100 for i in range(len(model.names))}
    return label, confidence, all_emotions

# ----------------- Image Analysis -----------------
def analyze_image(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    suggestion = "No face detected"
    for (x, y, w, h) in faces:
        face_roi = img[y:y+h, x:x+w]
        if face_roi.size == 0:
            continue

        label, conf, all_emotions = classify_emotion(face_roi)
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img, f"{label} ({conf:.1f}%)", (x, y - 10),
                    cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 2)

        suggestion = generate_dua(label)

        # Show all emotion probabilities
        offset_y = 25
        # cv2.putText(img, "Probabilities:", (10, 40), cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 0, 255), 2)
        # for i, (emo, score) in enumerate(all_emotions.items()):
        #     cv2.putText(img, f"{emo}: {score:.1f}%", (10, 60 + offset_y * i),
        #                 cv2.FONT_HERSHEY_COMPLEX, 0.6, (200, 255, 255), 1)
        cv2.putText(img, "Probabilities:", (10, 40),
            cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 0, 255), 2)

        for i, (emo, score) in enumerate(all_emotions.items()):
            text = f"{emo}:{score:.1f}%"
            x, y = 10, 80 + offset_y * i

            # Get text size
            (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_COMPLEX, 0.5, 1)

            # Draw filled rectangle background
            cv2.rectangle(img,
                  (x, y - text_h - baseline),
                  (x + text_w, y + baseline),
                  (20, 150, 255),   # background (B,G,R)
                  thickness= -1)

            cv2.putText(img, text, (x, y),
                cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)
            
    img = draw_wrapped_text(
        img,
        f"Dua: {suggestion[0]}",
        font=cv2.FONT_HERSHEY_COMPLEX,
        scale=0.6,
        color=(255, 255, 255),
        thickness=1,
        max_width=img.shape[1] - 20,
        start_pos=(10, img.shape[0] - 100),
        bg_color=(100, 100, 0)
    )
    # Show Arabic dua properly
    img = draw_arabic_text(img, suggestion[1], pos=(100, img.shape[0] - 80))
    
    return img

# ----------------- Webcam Mode -----------------
def webcam_mode():
    cap = cv2.VideoCapture(0)
    recording = False
    emotion_counter = collections.Counter()
    final_results_shown = False
    dominant_final = "neutral"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if recording:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                face_roi = frame[y:y+h, x:x+w]
                if face_roi.size == 0:
                    continue
                label, conf, all_emotions = classify_emotion(face_roi)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} ({conf:.1f}%)", (x, y - 10),
                            cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 2)

                emotion_counter[label] += 1
         
                # Show probabilities
                offset_y = 20
                cv2.putText(frame, "Probabilities:", (10, 50), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 0, 255), 2)
                for i, (emo, score) in enumerate(all_emotions.items()):
                    cv2.putText(frame, f"{emo}: {score:.1f}%", (10, 70 + offset_y * i),
                                cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 170, 255), 1)

                # frame = draw_wrapped_text(
                #     frame,
                #     f"Dua: {suggestion[0]}",
                #     font=cv2.FONT_HERSHEY_COMPLEX,
                #     scale=0.6,
                #     color=(255, 255, 255),
                #     thickness=1,
                #     max_width=frame.shape[1] - 20,
                #     start_pos=(10, frame.shape[0] - 80),
                #     bg_color=(100, 100, 0)
                # )

        elif final_results_shown and emotion_counter:
            dominant_final = emotion_counter.most_common(1)[0][0]
            cv2.putText(frame, "FINAL RESULTS", (10, 70),
                        cv2.FONT_HERSHEY_COMPLEX, 0.9, (0, 0, 255), 2)
            cv2.putText(frame, f"Dominant: {dominant_final}", (10, 100),
                        cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 200, 255), 2)

            y_offset = 140
            # for emo, count in emotion_counter.items():
            #      cv2.putText(frame, f"{emo}: {count}", (10, y_offset), 
            #                  cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1) 
                #  y_offset += 30
            for emo, count in emotion_counter.items():
                text = f"{emo}: {count}"

                # Get text size
                (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_COMPLEX, 0.5, 1)

                 # Draw filled rectangle as background
                cv2.rectangle(frame, 
                  (10, y_offset - text_h - baseline), 
                  (10 + text_w, y_offset + baseline), 
                  (170, 200, 50),  # background 
                  thickness=-1)   

                # Now put the text on top of rectangle
                cv2.putText(frame, text, (10, y_offset),
                cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)

                y_offset += 30


            frame = draw_wrapped_text(
                frame,
                f"Dua: {generate_dua(dominant_final)[0]}",
                font=cv2.FONT_HERSHEY_COMPLEX,
                scale=0.6,
                color=(255, 255, 255),
                thickness=1,
                max_width=frame.shape[1] - 20,
                start_pos=(10, frame.shape[0] - 90),
                bg_color=(100, 100, 0)
            )
            frame = draw_arabic_text(frame, generate_dua(dominant_final)[1], pos=(10, frame.shape[0] - 60))

        cv2.putText(frame, "Press S=Start, E=End, Q=Quit", (10, 30),
                    cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 255, 255), 1)

        cv2.imshow("Webcam Mode", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            recording = True
            final_results_shown = False
            emotion_counter.clear()
            print("Recording started...")

        elif key == ord('e'):
            recording = False
            if emotion_counter:
                final_results_shown = True
                dominant_final = emotion_counter.most_common(1)[0][0]
                print("\nFinal Results:", emotion_counter)
                print("Dominant Emotion:", dominant_final)
                # print("Suggested Dua:", draw_arabic_text(generate_dua(dominant_final)[1]))


        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ------------------ MAIN MENU ------------------
while True:
    bg = cv2.imread("background.png")
    bg = cv2.resize(bg, (800, 600))

    # Function to center text
    def put_centered_text(image, text, y, font, scale, color, thickness):
        text_size = cv2.getTextSize(text, font, scale, thickness)[0]
        text_x = (image.shape[1] - text_size[0]) // 2   # center horizontally
        cv2.putText(image, text, (text_x, y), font, scale, color, thickness, lineType=cv2.LINE_AA)

    # Add texts centered
    put_centered_text(bg, "WELCOME TO EMOTION DETECTION", 170,
                  cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)

    put_centered_text(bg, "[Press U] Upload Image", 240,
                  cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 2)

    put_centered_text(bg, "[Press W] Webcam Mode", 300,
                  cv2.FONT_HERSHEY_COMPLEX, 0.8, (100, 200, 200), 2)

    put_centered_text(bg, "[Press Q] Quit", 360,
                  cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 0, 0), 2)

    cv2.imshow("Menu", bg)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('u'):
        cv2.destroyWindow("Menu")
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg;*.png")])
        if path:
            analyzed_img = analyze_image(path)
            cv2.imshow("Image Analysis", analyzed_img)
            cv2.waitKey(0)
            cv2.destroyWindow("Image Analysis")

    elif key == ord('w'):
        cv2.destroyWindow("Menu")
        webcam_mode()

    elif key == ord('q'):
        break

cv2.destroyAllWindows()



'''
Classification Result: 
classes   top1_acc   top5_acc
all       0.655      0.991


Top-1 Accuracy = 0.655 → 65.5%
This means my model predicts the correct emotion as the top choice about 65.5% of the time.

Top-5 Accuracy = 0.991 → 99.1%
This means the correct emotion is in the top 5 predictions about 99.1% of the time (but since FER2013 has only 7 emotions, this almost means it's nearly always included).

So your final model accuracy = ~65.5% out of 100 (Top-1).
'''