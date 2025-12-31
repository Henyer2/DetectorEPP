import cv2
import torch
from ultralytics import YOLO
import numpy as np
import argparse
import sys
import os
import time
from pathlib import Path

class DetectorEPP:
    def __init__(self, model_path="best.pt", confidence=0.6, img_size=320):
        """
        Inicializa el detector de EPP
        
        Args:
            model_path: Ruta al modelo entrenado (.pt)
            confidence: Umbral de confianza para detecciones
            img_size: Tamaño de imagen para inferencia (más pequeño = más rápido)
        """
        self.confidence = confidence
        self.img_size = img_size
        
        # Verificar si el modelo existe
        if not os.path.exists(model_path):
            print(f"Error: No se encontró el modelo en {model_path}")
            sys.exit(1)
        
        # Cargar modelo entrenado
        try:
            self.model = YOLO(model_path)
            # Configurar para máximo rendimiento
            self.model.overrides['verbose'] = False
            
            # Detectar dispositivo disponible
            if torch.cuda.is_available():
                self.device = 'cuda'
                print(f"Modelo cargado exitosamente: {model_path}")
                print("Usando GPU: Sí")
            else:
                self.device = 'cpu'
                print(f"Modelo cargado exitosamente: {model_path}")
                print("Usando GPU: No (usando CPU)")
                
        except Exception as e:
            print(f"Error al cargar el modelo: {e}")
            sys.exit(1)
        
        # Clases de EPP según tu entrenamiento
        self.classes = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask',
                       'NO-Safety Vest', 'Person', 'Safety Cone',
                       'Safety Vest', 'machinery', 'vehicle']
        
        # Colores para cada clase (BGR)
        self.colors = {
            'Hardhat': (0, 255, 0),          # Verde
            'Mask': (255, 0, 0),             # Azul
            'NO-Hardhat': (0, 0, 255),       # Rojo
            'NO-Mask': (0, 0, 255),          # Rojo
            'NO-Safety Vest': (0, 0, 255),   # Rojo
            'Person': (255, 255, 0),         # Cian
            'Safety Cone': (0, 165, 255),    # Naranja
            'Safety Vest': (0, 255, 0),      # Verde
            'machinery': (128, 0, 128),      # Púrpura
            'vehicle': (255, 255, 255)       # Blanco
        }

    def detect_frame(self, frame):
        """
        Detecta EPP en un frame con optimizaciones de velocidad
        
        Args:
            frame: Frame de imagen (numpy array)
            
        Returns:
            frame con detecciones dibujadas
        """
        # Realizar predicción con optimizaciones
        results = self.model(frame, 
                           conf=self.confidence, 
                           imgsz=self.img_size,
                           verbose=False,
                           device=self.device)
        
        # Procesar resultados de forma más eficiente
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                # Convertir todo a numpy de una vez
                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                conf = boxes.conf.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int)
                
                # Dibujar todas las detecciones
                for i in range(len(xyxy)):
                    x1, y1, x2, y2 = xyxy[i]
                    confidence = conf[i]
                    class_id = cls[i]
                    
                    # Nombre de la clase
                    class_name = self.classes[class_id]
                    
                    # Color según la clase
                    color = self.colors.get(class_name, (255, 255, 255))
                    
                    # Dibujar bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Etiqueta simplificada
                    label = f"{class_name}: {confidence:.2f}"
                    
                    # Fondo para la etiqueta (más eficiente)
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                    cv2.rectangle(frame, (x1, y1 - label_size[1] - 5), 
                                (x1 + label_size[0], y1), color, -1)
                    
                    # Texto de la etiqueta
                    cv2.putText(frame, label, (x1, y1 - 3), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return frame

    def detect_webcam(self, camera_index=0, skip_frames=2):
        """Detección en tiempo real usando webcam con optimizaciones"""
        # Convertir camera_index a entero si es posible
        try:
            camera_idx = int(camera_index)
        except:
            camera_idx = 0
            
        cap = cv2.VideoCapture(camera_idx)
        
        if not cap.isOpened():
            print(f"Error: No se pudo abrir la cámara {camera_idx}")
            print("Prueba con diferentes índices: 0, 1, 2, 3...")
            return
        
        # Optimizar configuración de cámara
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Iniciando detección en tiempo real...")
        print("Presiona 'q' para salir")
        
        # Variables para calcular FPS y mantener detecciones
        fps_counter = 0
        fps_start_time = time.time()
        fps_display = 0
        frame_count = 0
        last_detections = None  # Guardar última detección válida
        
        while True:
            frame_start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                print("Error: No se pudo leer el frame")
                break
            
            # Procesar solo cada N frames para mejor rendimiento
            if frame_count % skip_frames == 0:
                frame_detected = self.detect_frame(frame)
                # Guardar las detecciones actuales
                last_detections = frame_detected.copy()
            else:
                # Usar las últimas detecciones válidas
                if last_detections is not None:
                    frame_detected = last_detections.copy()
                    # Actualizar solo el frame de fondo
                    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                    frame_detected = cv2.addWeighted(frame, 0.3, frame_detected, 0.7, 0)
                else:
                    frame_detected = frame
            
            frame_count += 1
            
            # Calcular FPS
            fps_counter += 1
            fps_elapsed = time.time() - fps_start_time
            
            if fps_elapsed >= 1.0:  # Actualizar FPS cada segundo
                fps_display = fps_counter / fps_elapsed
                fps_counter = 0
                fps_start_time = time.time()
            
            # Mostrar solo FPS en pantalla
            fps_text = f"FPS: {fps_display:.1f}"
            cv2.putText(frame_detected, fps_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Mostrar frame
            cv2.imshow('Detector EPP - Tiempo Real', frame_detected)
            
            # Salir con 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

    def detect_video(self, video_path, output_path=None):
        """
        Detección en archivo de video
        
        Args:
            video_path: Ruta al video de entrada
            output_path: Ruta para guardar video procesado (opcional)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: No se pudo abrir el video {video_path}")
            return
        
        # Propiedades del video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Configurar escritor de video si se especifica output
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"Procesando video: {video_path}")
        print("Presiona 'q' para salir")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detectar objetos
            frame_detected = self.detect_frame(frame)
            
            # Guardar frame si se especifica
            if writer:
                writer.write(frame_detected)
            
            # Mostrar frame
            cv2.imshow('Detector EPP - Video', frame_detected)
            
            # Salir con 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        if output_path:
            print(f"Video procesado guardado en: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Detector de EPP en tiempo real')
    parser.add_argument('--model', type=str, default='best.pt', 
                       help='Ruta al modelo entrenado (.pt)')
    parser.add_argument('--confidence', type=float, default=0.6,
                       help='Umbral de confianza (0.0-1.0)')
    parser.add_argument('--imgsz', type=int, default=320,
                       help='Tamaño de imagen para inferencia (320=rápido, 640=normal)')
    parser.add_argument('--skip-frames', type=int, default=2,
                       help='Procesar cada N frames (2=más rápido, 1=más preciso)')
    parser.add_argument('--source', type=str, default='webcam',
                       help='Fuente: "webcam" o ruta al video')
    parser.add_argument('--output', type=str, default=None,
                       help='Ruta para guardar video procesado')
    
    args = parser.parse_args()
    
    # Crear detector con optimizaciones
    detector = DetectorEPP(model_path=args.model, 
                          confidence=args.confidence,
                          img_size=args.imgsz)
    
    # Ejecutar según la fuente
    if args.source == 'webcam':
        detector.detect_webcam(camera_index=0, skip_frames=args.skip_frames)
    elif args.source.isdigit():  # Si es un número (índice de cámara)
        detector.detect_webcam(camera_index=int(args.source), skip_frames=args.skip_frames)
    else:
        detector.detect_video(args.source, args.output)

if __name__ == "__main__":
    main()