"""
coletar_DADOS.py
 
Este script liga a webcam, detecta sua mão usando o MediaPipe e salva as
coordenadas dos 21 pontos-chave (landmarks) da mão em um arquivo CSV.
 
Cada landmark tem 3 coordenadas (x, y, z), então cada "amostra" vira uma
linha com 21 * 3 = 63 números + o rótulo do gesto (ex: "mao_aberta").
 
COMO USAR:
1. Rode o script: python collect_data.py
2. Digite o nome do gesto que você vai fazer (ex: mao_aberta)
3. Posicione a mão na frente da câmera nesse formato
4. Pressione a barra de espaço várias vezes para capturar amostras
   (tente variar levemente o ângulo/posição da mão a cada captura -
   isso ajuda o modelo a generalizar melhor)
5. Pressione 'q' para trocar de gesto ou sair
 
Repita para cada gesto da sua lista (sugestão: colete pelo menos
100-150 amostras por gesto).
"""
 
import cv2
import mediapipe as mp
import csv
import os
 
# Lista de gestos que que será necessário parareconhecer.
# Você pode editar esta lista para adicionar ou remover gestos da lista.
GESTOS = ["mao_aberta", "punho_fechado", "joinha", "paz_e_amor", "ok"]
 
CSV_PATH = "dados_gestos.csv"
 
# Configuração do detector de mãos do MediaPipe.
# max_num_hands=1 -> Só rastreia uma mão por vez (mais simples pra começar)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)
 
 
def extrair_landmarks(resultado_maos):
    #Convertendo os landmarks (pontos de referência) detectados em uma lista plana de números.
    hand_landmarks = resultado_maos.multi_hand_landmarks[0]
    linha = []
    for ponto in hand_landmarks.landmark:
        linha.extend([ponto.x, ponto.y, ponto.z])
    return linha
 
 
def garantir_cabecalho():
    #Cria o CSV com cabeçalho se ele ainda não existir.
    if not os.path.exists(CSV_PATH):
        colunas = [f"{eixo}{i}" for i in range(21) for eixo in ("x", "y", "z")]
        colunas.append("gesto")
        with open(CSV_PATH, "w", newline="") as f:
            csv.writer(f).writerow(colunas)
 
 
def main():
    garantir_cabecalho()
 
    print("Gestos disponíveis:", GESTOS)
    gesto_atual = input("Digite o nome do gesto que você vai capturar agora: ").strip()
 
    cap = cv2.VideoCapture(0)
    contador = 0
 
    print("\nControles: [ESPAÇO] captura uma amostra | [q] sai\n")
 
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            print("Não consegui acessar a webcam.")
            break
 
        # A biblioteca MediaPipe espera imagens em RGB, mas o OpenCV captura em BGR
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = hands.process(frame_rgb)
 
        if resultado.multi_hand_landmarks:
            for hand_landmarks in resultado.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
 
        # Mostra informações na tela
        cv2.putText(frame, f"Gesto: {gesto_atual}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Amostras coletadas: {contador}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Coleta de dados - gestos", frame)
 
        tecla = cv2.waitKey(1) & 0xFF
 
        if tecla == ord(" ") and resultado.multi_hand_landmarks:
            linha = extrair_landmarks(resultado)
            linha.append(gesto_atual)
            with open(CSV_PATH, "a", newline="") as f:
                csv.writer(f).writerow(linha)
            contador += 1
            print(f"Amostra {contador} salva para '{gesto_atual}'")
 
        elif tecla == ord("q"):
            break
 
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nTotal de {contador} amostras salvas em {CSV_PATH}")
 
 
if __name__ == "__main__":
    main()
