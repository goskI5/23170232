import java.util.ArrayList;
import java.util.List;

/**
 * Uso: java Main [algoritmo] [inicial] [meta] [--path]
 *   algoritmo: bfs | dfs | ucs | dls | ids | greedy | astar | all   (por defecto: all)
 *   inicial / meta: 9 caracteres, 0 (o _) es el hueco   (por defecto: 762103458 -> 123456780)
 *   --path: imprime cada tablero del camino solución
 */
public class Main {
    private static final int DLS_LIMIT = 82;
    private static final int IDS_MAX = 60;

    public static void main(String[] args) {
        List<String> positional = new ArrayList<>();
        boolean showPath = false;
        for (String a : args) {
            if (a.equals("--path")) showPath = true;
            else positional.add(a);
        }
        String algorithm = positional.size() > 0 ? positional.get(0).toLowerCase() : "all";
        Board start = Board.parse(positional.size() > 1 ? positional.get(1) : "762103458");
        Board goal = Board.parse(positional.size() > 2 ? positional.get(2) : "123456780");

        if (start.isSolvable() != goal.isSolvable()) {
            System.out.println("Este estado inicial no puede llegar a la meta (paridad distinta).");
            return;
        }

        Solver solver = new Solver(goal);
        List<SearchResult> results = new ArrayList<>();
        switch (algorithm) {
            case "bfs" -> results.add(solver.breadthFirst(start));
            case "dfs" -> results.add(solver.depthFirst(start));
            case "ucs" -> results.add(solver.uniformCost(start));
            case "dls" -> results.add(solver.depthLimited(start, DLS_LIMIT));
            case "ids" -> results.add(solver.iterativeDeepening(start, IDS_MAX));
            case "greedy" -> results.add(solver.greedy(start));
            case "astar" -> results.add(solver.aStar(start));
            case "all" -> {
                results.add(solver.breadthFirst(start));
                results.add(solver.uniformCost(start));
                results.add(solver.depthFirst(start));
                results.add(solver.depthLimited(start, DLS_LIMIT));
                results.add(solver.iterativeDeepening(start, IDS_MAX));
                results.add(solver.greedy(start));
                results.add(solver.aStar(start));
            }
            default -> {
                System.out.println("Algoritmo desconocido: " + algorithm);
                return;
            }
        }

        printTable(results);
        if (showPath) {
            for (SearchResult r : results) {
                if (!r.found()) continue;
                System.out.println("\n== " + r.algorithm() + " (" + r.pathLength() + " movimientos) ==");
                for (Board b : r.path()) {
                    System.out.println(b);
                }
            }
        }
    }

    private static void printTable(List<SearchResult> results) {
        String format = "%-10s %-6s %8s %10s %10s %10s %8s%n";
        System.out.printf(format, "Algoritmo", "Meta", "Pasos", "Expandidos", "Generados", "MaxFrontera", "ms");
        for (SearchResult r : results) {
            System.out.printf(format, r.algorithm(), r.found() ? "si" : "no",
                    r.found() ? r.pathLength() : "-", r.expanded(), r.generated(), r.peakFrontier(), r.elapsedMillis());
        }
    }
}
