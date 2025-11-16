import cv2  # pyright: ignore[reportMissingImports]
import numpy as np
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]
import os

class HoughTransform:
    def __init__(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"No se encontró: {image_path}")
        
        self.original = cv2.imread(image_path)
        self.gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY)
        self.edges = None
        self.lines = None
        self.circles = None
        
        print(f"Imagen cargada: {self.original.shape[1]}x{self.original.shape[0]} px")
    
    def detect_edges(self):
        """Preprocesamiento: detección de bordes con Canny"""
        blurred = cv2.GaussianBlur(self.gray, (5, 5), 1.5)
        self.edges = cv2.Canny(blurred, 100, 200)
        
        print(f"Bordes detectados: {np.sum(self.edges > 0)} píxeles")
        return self.edges
    
    def hough_lines(self):
        """
        TRANSFORMACIÓN DE HOUGH PARA RECTAS
        
        Teoría:
        - Convierte puntos (x,y) del espacio imagen → espacio parámetros (ρ,θ)
        - Ecuación: ρ = x·cos(θ) + y·sin(θ)
        - Cada punto genera una sinusoide en el espacio (ρ,θ)
        - Las intersecciones de sinusoides = rectas en la imagen
        """
        print("\n" + "="*60)
        print("TRANSFORMACIÓN DE HOUGH - RECTAS")
        print("="*60)
        
        self.lines = cv2.HoughLinesP(
            self.edges,
            rho=1,              
            theta=np.pi/180,    
            threshold=80,      
            minLineLength=40,   
            maxLineGap=20       
        )
        
        if self.lines is not None:
            print(f"Líneas detectadas: {len(self.lines)}")
            
            print("\nEjemplo de líneas (primeras 5):")
            for i, line in enumerate(self.lines[:5]):
                x1, y1, x2, y2 = line[0]
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                angle = np.degrees(np.arctan2(y2-y1, x2-x1))
                print(f"  Línea {i+1}: longitud={length:.1f}px, ángulo={angle:.1f}°")
        else:
            print("No se detectaron líneas")
        
        return self.lines
    
    def hough_circles(self, target_radius_small=20, target_radius_large=120):
        """
        TRANSFORMACIÓN DE HOUGH PARA CIRCUNFERENCIAS
        
        Teoría:
        - Espacio de parámetros 3D: (a, b, r)
        - Ecuación: (x-a)² + (y-b)² = r²
        - Acumula votos para posibles centros (a,b) y radios r
        
        Args:
            target_radius_small: Radio estimado para tornillos (default: 20px)
            target_radius_large: Radio estimado para círculo principal (default: 120px)
        """
        print("\n" + "="*60)
        print("TRANSFORMACIÓN DE HOUGH - CIRCUNFERENCIAS")
        print("="*60)
        print(f"Radios objetivo: {target_radius_small}px (tornillos), {target_radius_large}px (círculo)")
        
        self.circles = cv2.HoughCircles(
            self.gray,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=40,          
            param1=200,          
            param2=40,           
            minRadius=int(target_radius_small * 0.7),    
            maxRadius=int(target_radius_large * 1.3)
        )
        
        if self.circles is not None:
            self.circles = np.uint16(np.around(self.circles))
            print(f"Círculos detectados: {len(self.circles[0])}")
            
            print("\nDetalles de círculos:")
            for i, circle in enumerate(self.circles[0]):
                x, y, r = circle
                tipo = "Círculo grande" if r > 60 else "Tornillo"
                print(f"  {tipo}: centro=({x},{y}), radio={r}px")
        else:
            print("No se detectaron círculos")
        
        return self.circles
    
    def visualize(self, save_path="resultados.png"):
        img_lines = self.original.copy()
        img_circles = self.original.copy()
        img_combined = self.original.copy()
        
        if self.lines is not None:
            for line in self.lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(img_lines, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.line(img_combined, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        if self.circles is not None:
            for circle in self.circles[0]:
                x, y, r = circle
                cv2.circle(img_circles, (x, y), r, (255, 0, 0), 3)
                cv2.circle(img_circles, (x, y), 3, (0, 0, 255), -1)
                cv2.circle(img_combined, (x, y), r, (255, 0, 0), 3)
                cv2.circle(img_combined, (x, y), 3, (0, 0, 255), -1)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Transformación de Hough', fontsize=14, weight='bold')
        
        axes[0, 0].imshow(cv2.cvtColor(self.original, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Imagen Original')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(self.gray, cmap='gray')
        axes[0, 1].set_title('Escala de Grises')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(self.edges, cmap='gray')
        axes[0, 2].set_title('Bordes (Canny)\n[Preprocesamiento]')
        axes[0, 2].axis('off')
        
        n_lines = len(self.lines) if self.lines is not None else 0
        axes[1, 0].imshow(cv2.cvtColor(img_lines, cv2.COLOR_BGR2RGB))
        axes[1, 0].set_title(f'Rectas Detectadas\n({n_lines} líneas)')
        axes[1, 0].axis('off')
        
        n_circles = len(self.circles[0]) if self.circles is not None else 0
        axes[1, 1].imshow(cv2.cvtColor(img_circles, cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title(f'Círculos Detectados\n({n_circles} círculos)')
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(cv2.cvtColor(img_combined, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title('Detección Combinada')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"\n✓ Imagen guardada: {save_path}")
        plt.show()
    
def main():
    print("="*60)
    print("Rodríguez, Juan Martín - TP4")
    print("="*60 + "\n")
    
    IMAGE_PATH = "motor.png"
    
    RADIO_TORNILLOS = 20
    RADIO_CIRCULO_GRANDE = 120
    
    try:
        detector = HoughTransform(IMAGE_PATH)
        detector.detect_edges()
        detector.hough_lines()
        detector.hough_circles(
            target_radius_small=RADIO_TORNILLOS,
            target_radius_large=RADIO_CIRCULO_GRANDE
        )
        detector.visualize()
        
        print("Proceso completado\n")
        
    except Exception as e:
        print(f"ERROR: {e}\n")


if __name__ == "__main__":
    main()