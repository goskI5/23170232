import java.util.List;

/** Resultado y métricas de una ejecución de búsqueda. */
public record SearchResult(
        String algorithm,
        boolean found,
        List<Board> path,
        String moves,
        long expanded,
        long generated,
        int peakFrontier,
        long elapsedMillis) {

    public int pathLength() {
        return found ? moves.length() : -1;
    }
}
