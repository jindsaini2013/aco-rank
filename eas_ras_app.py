import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import random

# ----------------------------
# Distance Matrix
# ----------------------------
distance_matrix = np.array([
    [0, 10, 12, 11, 14],
    [10, 0, 13, 15, 8],
    [12, 13, 0, 9, 14],
    [11, 15, 9, 0, 16],
    [14, 8, 14, 16, 0]
])

N = len(distance_matrix)

# Coordinates for plotting
city_coords = np.array([
    [0, 0],
    [2, 6],
    [5, 3],
    [6, 7],
    [8, 2]
])

eta = 1 / (distance_matrix + np.eye(N))


# ----------------------------
# Ant Class
# ----------------------------
class Ant:
    def __init__(self, n):
        self.tour = []
        self.visited = set()
        self.n = n

    def visit(self, city):
        self.tour.append(city)
        self.visited.add(city)

    def length(self):
        dist = 0
        for i in range(len(self.tour)-1):
            dist += distance_matrix[self.tour[i]][self.tour[i+1]]
        dist += distance_matrix[self.tour[-1]][self.tour[0]]
        return dist


# ----------------------------
# Selection Function
# ----------------------------
def select_next(ant, pheromone, alpha, beta):
    current = ant.tour[-1]
    probs = []

    for j in range(N):
        if j not in ant.visited:
            val = (pheromone[current][j]**alpha) * (eta[current][j]**beta)
            probs.append((j, val))

    total = sum(p for _, p in probs)
    probs = [(city, p/total) for city, p in probs]

    r = random.random()
    cum = 0

    for city, prob in probs:
        cum += prob
        if r <= cum:
            return city

    return probs[-1][0]


# ----------------------------
# Elitist Ant System
# ----------------------------
def elitist_ant_system(n_ants, iterations, alpha, beta, rho, e):
    pheromone = np.ones((N, N))
    best_tour = None
    best_length = float('inf')
    history = []

    for _ in range(iterations):
        ants = [Ant(N) for _ in range(n_ants)]

        for ant in ants:
            ant.visit(random.randint(0, N-1))

            while len(ant.visited) < N:
                ant.visit(select_next(ant, pheromone, alpha, beta))

            length = ant.length()

            if length < best_length:
                best_length = length
                best_tour = ant.tour

        history.append(best_length)

        pheromone *= (1 - rho)

        # Normal update
        for ant in ants:
            length = ant.length()
            for i in range(N):
                a = ant.tour[i]
                b = ant.tour[(i+1) % N]
                pheromone[a][b] += 1 / length
                pheromone[b][a] += 1 / length

        # Elitist update
        for i in range(N):
            a = best_tour[i]
            b = best_tour[(i+1) % N]
            pheromone[a][b] += e * (1 / best_length)
            pheromone[b][a] += e * (1 / best_length)

    return best_tour, best_length, history


# ----------------------------
# Rank-Based Ant System
# ----------------------------
def rank_based_ant_system(n_ants, iterations, alpha, beta, rho, w):
    pheromone = np.ones((N, N))
    best_tour = None
    best_length = float('inf')
    history = []

    for _ in range(iterations):
        ants = []

        for _ in range(n_ants):
            ant = Ant(N)
            ant.visit(random.randint(0, N-1))

            while len(ant.visited) < N:
                ant.visit(select_next(ant, pheromone, alpha, beta))

            ants.append((ant, ant.length()))

        ants.sort(key=lambda x: x[1])

        if ants[0][1] < best_length:
            best_length = ants[0][1]
            best_tour = ants[0][0].tour

        history.append(best_length)

        pheromone *= (1 - rho)

        # Rank update
        for rank in range(min(w, len(ants))):
            ant, length = ants[rank]
            weight = w - rank

            for i in range(N):
                a = ant.tour[i]
                b = ant.tour[(i+1) % N]
                pheromone[a][b] += weight * (1 / length)
                pheromone[b][a] += weight * (1 / length)

    return best_tour, best_length, history


# ----------------------------
# Plot Functions
# ----------------------------
def plot_path(tour):
    fig, ax = plt.subplots()

    x = city_coords[:, 0]
    y = city_coords[:, 1]

    ax.scatter(x, y)

    for i in range(len(tour)):
        a = city_coords[tour[i]]
        b = city_coords[tour[(i+1)%len(tour)]]
        ax.plot([a[0], b[0]], [a[1], b[1]])

    for i, (xi, yi) in enumerate(city_coords):
        ax.text(xi, yi, str(i))

    return fig


def plot_convergence(history):
    fig, ax = plt.subplots()
    ax.plot(history)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Best Length")
    return fig


# ----------------------------
# STREAMLIT UI
# ----------------------------
st.title("EAS & RAS for TSP 🐜")

algo = st.selectbox("Choose Algorithm", [
    "Elitist Ant System",
    "Rank-Based Ant System"
])

n_ants = st.slider("Number of Ants", 1, 20, 5)
iterations = st.slider("Iterations", 10, 200, 50)
alpha = st.slider("Alpha", 0.5, 5.0, 1.0)
beta = st.slider("Beta", 0.5, 5.0, 2.0)
rho = st.slider("Evaporation Rate", 0.1, 0.9, 0.5)

# Special parameters
if algo == "Elitist Ant System":
    e = st.slider("Elitist Weight (e)", 1, 10, 5)

if algo == "Rank-Based Ant System":
    w = st.slider("Top Ranked Ants (w)", 1, 10, 3)

# Run
if st.button("Run"):
    if algo == "Elitist Ant System":
        tour, length, history = elitist_ant_system(n_ants, iterations, alpha, beta, rho, e)
    else:
        tour, length, history = rank_based_ant_system(n_ants, iterations, alpha, beta, rho, w)

    st.subheader("Best Tour")
    st.write(tour)

    st.subheader("Tour Length")
    st.write(length)

    st.subheader("Path Visualization")
    st.pyplot(plot_path(tour))

    st.subheader("Convergence Graph")
    st.pyplot(plot_convergence(history))
    