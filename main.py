import face_recognition
import numpy as np
import json
import os
import cv2 


FACES_FOLDER = "faces"
DATA_FILE = "data.json"


known_face_encodings = []
known_face_names = []


print("Cargando base de datos de rostros...")
try:
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        faces_data = json.load(f)
except FileNotFoundError:
    print(f"Error: El archivo {DATA_FILE} no fue encontrado.")
    exit()


for person in faces_data:
    name = person["nombre"]
    img_filename = person["nombre_imagen"]
    img_path = os.path.join(FACES_FOLDER, img_filename)
    
    try:

        bgr_image = cv2.imread(img_path)

        if bgr_image is None:

            print(f"Error: No se pudo cargar la imagen {img_filename}. Revise la ruta o el archivo.")
            continue

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        
        face_encodings = face_recognition.face_encodings(rgb_image)
        
        if face_encodings:
            known_face_encodings.append(face_encodings[0])
            known_face_names.append(name)
            print(f"Codificado: {name}")
        else:
            print(f"No se detectó ningún rostro en {img_filename}")
            
    except Exception as e:
        print(f"Error inesperado al procesar {img_filename}: {e}")
        
print("\nCodificación de rostros conocidos completada.")


unknown_image_path = "prueba_facu.jpg" 
print(f"\nIntentando reconocer rostros en: {unknown_image_path}...")

try:

    bgr_unknown_image = cv2.imread(unknown_image_path)

    if bgr_unknown_image is None:
         raise FileNotFoundError(f"No se pudo cargar la imagen de prueba. Revise si existe: {unknown_image_path}")
         

    unknown_image = cv2.cvtColor(bgr_unknown_image, cv2.COLOR_BGR2RGB)
    
    frame = bgr_unknown_image 

    face_locations = face_recognition.face_locations(unknown_image)
    unknown_face_encodings = face_recognition.face_encodings(unknown_image, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, unknown_face_encodings):
        
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Desconocido"
        
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)
        
        if matches[best_match_index]:
            name = known_face_names[best_match_index]
        
        print(f"Rostro detectado en la posición ({left}, {top}, {right}, {bottom})")
        print(f"Resultado: ¡Es {name}!")
        
        color = (0, 255, 0) if name != "Desconocido" else (0, 0, 255)
        
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.7, (255, 255, 255), 1) # Texto blanco

    cv2.imshow('reconocimiento Facial', frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
        
except FileNotFoundError as e:
    print(f"error: {e}")
except Exception as e:
    print(f"error inesperado como: {e}")