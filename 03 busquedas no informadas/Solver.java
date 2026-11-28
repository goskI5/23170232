import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;
import java.util.function.ToIntFunction;

/** Algoritmos de búsqueda sobre el 8-puzzle. Cada método devuelve un {@link SearchResult}. */
public final class Solver {

    /** Nodo del árbol de búsqueda: tablero, nodo padre, costo acumulado y movimiento que lo generó. */
    private record Step(Board board, Step parent, int cost, char via) {
        Step child(Board.Move move) {
            return new Step(move.result(), this, cost + 1, move.direction());
        }
    }

    /** Contadores compartidos por todos los algoritmos. */
    private static final class Stats {
        long expanded;
        long generated;
        int peak;
        final long startNanos = System.nanoTime();

        void observeFrontier(int size) {
            if (size > peak) peak = size;
        }

        long elapsedMillis() {
            return (System.nanoTime() - startNanos) / 1_000_000;
        }
    }

    private final Board goal;

    public Solver(Board goal) {
        this.goal = goal;
    }

    // ---------------------------------------------------------------- no informadas

    /** Anchura: cola FIFO. Se marca como visto al encolar, así no hay duplicados en la frontera. */
    public SearchResult breadthFirst(Board start) {
        Stats stats = new Stats();
        Deque<Step> frontier = new ArrayDeque<>();
        Set<Board> seen = new HashSet<>();
        Step root = new Step(start, null, 0, '-');
        frontier.addLast(root);
        seen.add(start);

        while (!frontier.isEmpty()) {
            Step current = frontier.pollFirst();
            stats.expanded++;
            if (current.board().equals(goal)) {
                return success("BFS", current, stats);
            }
            for (Board.Move move : current.board().moves()) {
                if (seen.add(move.result())) {
                    stats.generated++;
                    frontier.addLast(current.child(move));
                }
            }
            stats.observeFrontier(frontier.size());
        }
        return failure("BFS", stats);
    }

    /** Profundidad: pila LIFO con conjunto de cerrados. */
    public SearchResult depthFirst(Board start) {
        Stats stats = new Stats();
        Deque<Step> frontier = new ArrayDeque<>();
        Set<Board> closed = new HashSet<>();
        frontier.push(new Step(start, null, 0, '-'));

        while (!frontier.isEmpty()) {
            Step current = frontier.pop();
            if (!closed.add(current.board())) {
                continue;
            }
            stats.expanded++;
            if (current.board().equals(goal)) {
                return success("DFS", current, stats);
            }
            for (Board.Move move : current.board().moves()) {
                if (!closed.contains(move.result())) {
                    stats.generated++;
                    frontier.push(current.child(move));
                }
            }
            stats.observeFrontier(frontier.size());
        }
        return failure("DFS", stats);
    }

    /** Costo uniforme: cola de prioridad ordenada por costo acumulado g(n). */
    public SearchResult uniformCost(Board start) {
        return bestFirst("UCS", start, step -> step.cost());
    }

    /**
     * Profundidad limitada (recursiva). Se recuerda la menor profundidad con la que se llegó a cada
     * tablero; solo se vuelve a explorar si ahora se llega con menos profundidad, de modo que la
     * poda por repetidos no descarta caminos que sí caben dentro del límite.
     */
    public SearchResult depthLimited(Board start, int limit) {
        Stats stats = new Stats();
        Map<Board, Integer> shallowest = new HashMap<>();
        Step found = limitedVisit(new Step(start, null, 0, '-'), limit, shallowest, stats);
        String name = "DLS(" + limit + ")";
        return found != null ? success(name, found, stats) : failure(name, stats);
    }

    private Step limitedVisit(Step node, int limit, Map<Board, Integer> shallowest, Stats stats) {
        Integer previous = shallowest.get(node.board());
        if (previous != null && previous <= node.cost()) {
            return null;
        }
        shallowest.put(node.board(), node.cost());
        stats.expanded++;
        stats.observeFrontier(node.cost() + 1); // memoria ≈ profundidad de la recursión

        if (node.board().equals(goal)) {
            return node;
        }
        if (node.cost() == limit) {
            return null;
        }
        for (Board.Move move : node.board().moves()) {
            stats.generated++;
            Step hit = limitedVisit(node.child(move), limit, shallowest, stats);
            if (hit != null) {
                return hit;
            }
        }
        return null;
    }

    /** Profundidad iterativa: repite la búsqueda limitada con límites 0, 1, 2... acumulando métricas. */
    public SearchResult iterativeDeepening(Board start, int maxLimit) {
        Stats total = new Stats();
        for (int limit = 0; limit <= maxLimit; limit++) {
            Stats round = new Stats();
            Map<Board, Integer> shallowest = new HashMap<>();
            Step found = limitedVisit(new Step(start, null, 0, '-'), limit, shallowest, round);
            total.expanded += round.expanded;
            total.generated += round.generated;
            total.observeFrontier(round.peak);
            if (found != null) {
                return success("IDS", found, total);
            }
        }
        return failure("IDS", total);
    }

    // ---------------------------------------------------------------- informadas (extra)

    /** Voraz: ordena solo por la heurística h(n). No garantiza el camino más corto. */
    public SearchResult greedy(Board start) {
        return bestFirst("Greedy", start, step -> step.board().manhattanTo(goal));
    }

    /** A*: ordena por f(n) = g(n) + h(n) con distancia Manhattan (admisible). */
    public SearchResult aStar(Board start) {
        return bestFirst("A*", start, step -> step.cost() + step.board().manhattanTo(goal));
    }

    /** Búsqueda de mejor-primero genérica: UCS, Voraz y A* solo cambian la función de prioridad. */
    private SearchResult bestFirst(String name, Board start, ToIntFunction<Step> priority) {
        Stats stats = new Stats();
        PriorityQueue<Step> frontier = new PriorityQueue<>((a, b) -> Integer.compare(priority.applyAsInt(a), priority.applyAsInt(b)));
        Map<Board, Integer> bestCost = new HashMap<>();
        Set<Board> closed = new HashSet<>();
        Step root = new Step(start, null, 0, '-');
        frontier.add(root);
        bestCost.put(start, 0);

        while (!frontier.isEmpty()) {
            Step current = frontier.poll();
            if (!closed.add(current.board())) {
                continue;
            }
            stats.expanded++;
            if (current.board().equals(goal)) {
                return success(name, current, stats);
            }
            for (Board.Move move : current.board().moves()) {
                Step next = current.child(move);
                Integer known = bestCost.get(next.board());
                if (!closed.contains(next.board()) && (known == null || next.cost() < known)) {
                    bestCost.put(next.board(), next.cost());
                    stats.generated++;
                    frontier.add(next);
                }
            }
            stats.observeFrontier(frontier.size());
        }
        return failure(name, stats);
    }

    // ---------------------------------------------------------------- utilidades

    private SearchResult success(String name, Step last, Stats stats) {
        List<Board> boards = new ArrayList<>();
        StringBuilder moves = new StringBuilder();
        for (Step s = last; s != null; s = s.parent()) {
            boards.add(s.board());
            if (s.parent() != null) moves.append(s.via());
        }
        Collections.reverse(boards);
        moves.reverse();
        return new SearchResult(name, true, boards, moves.toString(),
                stats.expanded, stats.generated, stats.peak, stats.elapsedMillis());
    }

    private SearchResult failure(String name, Stats stats) {
        return new SearchResult(name, false, List.of(), "",
                stats.expanded, stats.generated, stats.peak, stats.elapsedMillis());
    }
}
