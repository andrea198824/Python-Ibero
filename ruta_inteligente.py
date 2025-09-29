#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proyecto: Sistema Inteligente de Rutas en Transporte Masivo
Autor: Liseth Andrea Gutiérrez Carvajal
Descripción:
    Este sistema importa su base de conocimiento desde un archivo JSON externo
    (estaciones, líneas, conexiones y transbordos) y aplica búsqueda heurística (A*)
    para encontrar la mejor ruta entre dos estaciones del sistema de transporte masivo.
"""

import heapq
import math
import json

with open("kb_example.json", "r", encoding="utf-8") as f:
    kb = json.load(f)

stations = {k: (v[0], (v[1], v[2])) for k, v in kb["stations"].items()}
routes = [(l[0], l[1], l[2], l[3]) for l in kb["lines"]]
transfers = [(t[0], t[1], t[2], t[3]) for t in kb["transfers"]]

def buildGraph():
    graph = {}
    for line, origin, destination, time in routes:
        graph.setdefault(origin, []).append((destination, time, line))
        graph.setdefault(destination, []).append((origin, time, line))
    return graph

graph = buildGraph()

def calculateHeuristic(nodeA, nodeB):
    (x1, y1) = stations[nodeA][1]
    (x2, y2) = stations[nodeB][1]
    return math.hypot(x2 - x1, y2 - y1)

def getTransferPenalty(station, fromLine, toLine):
    if fromLine == toLine:
        return 0
    for s, l1, l2, penalty in transfers:
        if s == station and {l1, l2} == {fromLine, toLine}:
            return penalty
    return 999  # si no existe transbordo permitido

def aStarSearch(startStation, goalStation):
    frontier = [(0, startStation, [], 0, None)]  
    visited = {}

    while frontier:
        estimatedTotal, currentStation, path, costSoFar, currentLine = heapq.heappop(frontier)

        if currentStation == goalStation:
            return path + [(currentStation, currentLine)], costSoFar

        if (currentStation, currentLine) in visited and visited[(currentStation, currentLine)] <= costSoFar:
            continue
        visited[(currentStation, currentLine)] = costSoFar

        for neighbor, travelTime, line in graph.get(currentStation, []):
            penalty = getTransferPenalty(currentStation, currentLine, line) if currentLine else 0
            newCost = costSoFar + travelTime + penalty
            estimate = newCost + calculateHeuristic(neighbor, goalStation)
            heapq.heappush(frontier, (estimate, neighbor, path + [(currentStation, line)], newCost, line))

    return None, float("inf")


if __name__ == "__main__":
    startStation, goalStation = "s1", "s5"  # de Estación Central a Terminal
    bestRoute, totalCost = aStarSearch(startStation, goalStation)

    print("Mejor ruta encontrada:")
    for station, line in bestRoute:
        name = stations[station][0]
        print(f" - {name} (Línea {line if line else '-'})")
    print(f"\nTiempo total estimado: {totalCost} minutos")
