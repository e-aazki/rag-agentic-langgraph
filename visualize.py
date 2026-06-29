from graph import graph
from IPython.display import Image, display

# Sauvegarde en image
try:
    img = graph.get_graph().draw_mermaid_png()
    with open("graph.png", "wb") as f:
        f.write(img)
    print("Graphe visualisé dans graph.png")
except Exception as e:
    print("Erreur de visualisation :", e)