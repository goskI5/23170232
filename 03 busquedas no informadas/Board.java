import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Tablero inmutable del 8-puzzle. Las fichas se guardan en un arreglo de 9 enteros
 * en orden de filas; el 0 representa el hueco.
 */
public final class Board {
    public static final int SIDE = 3;
    public static final int CELLS = SIDE * SIDE;

    /** Un movimiento posible: el tablero resultante y la dirección en que se movió el hueco. */
    public record Move(Board result, char direction) {}

    private final int[] cells;
    private final int blankIndex;

    private Board(int[] cells) {
        this.cells = cells;
        int idx = -1;
        for (int i = 0; i < cells.length; i++) {
            if (cells[i] == 0) {
                idx = i;
                break;
            }
        }
        this.blankIndex = idx;
    }

    /** Crea un tablero desde un texto de 9 caracteres. El hueco puede ser '0', '_' o ' '. */
    public static Board parse(String text) {
        if (text.length() != CELLS) {
            throw new IllegalArgumentException("El tablero debe tener " + CELLS + " caracteres: '" + text + "'");
        }
        int[] values = new int[CELLS];
        boolean[] seen = new boolean[CELLS];
        for (int i = 0; i < CELLS; i++) {
            char c = text.charAt(i);
            int v = (c == '_' || c == ' ') ? 0 : Character.digit(c, 10);
            if (v < 0 || v >= CELLS || seen[v]) {
                throw new IllegalArgumentException("Tablero inválido (carácter repetido o fuera de rango): '" + text + "'");
            }
            seen[v] = true;
            values[i] = v;
        }
        return new Board(values);
    }

    /** Un tablero es resoluble si el número de inversiones es par (tamaño impar). */
    public boolean isSolvable() {
        int inversions = 0;
        for (int i = 0; i < CELLS; i++) {
            for (int j = i + 1; j < CELLS; j++) {
                if (cells[i] != 0 && cells[j] != 0 && cells[i] > cells[j]) {
                    inversions++;
                }
            }
        }
        return inversions % 2 == 0;
    }

    /** Todos los tableros alcanzables con un solo movimiento del hueco. */
    public List<Move> moves() {
        List<Move> result = new ArrayList<>(4);
        int row = blankIndex / SIDE;
        int col = blankIndex % SIDE;
        if (row > 0) result.add(slide(blankIndex - SIDE, 'U'));
        if (row < SIDE - 1) result.add(slide(blankIndex + SIDE, 'D'));
        if (col > 0) result.add(slide(blankIndex - 1, 'L'));
        if (col < SIDE - 1) result.add(slide(blankIndex + 1, 'R'));
        return result;
    }

    private Move slide(int target, char direction) {
        int[] copy = cells.clone();
        copy[blankIndex] = copy[target];
        copy[target] = 0;
        return new Move(new Board(copy), direction);
    }

    /** Suma de distancias Manhattan de cada ficha a su posición en el objetivo. */
    public int manhattanTo(Board goal) {
        int[] goalPos = new int[CELLS];
        for (int i = 0; i < CELLS; i++) {
            goalPos[goal.cells[i]] = i;
        }
        int total = 0;
        for (int i = 0; i < CELLS; i++) {
            int tile = cells[i];
            if (tile == 0) continue;
            int g = goalPos[tile];
            total += Math.abs(i / SIDE - g / SIDE) + Math.abs(i % SIDE - g % SIDE);
        }
        return total;
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof Board other && Arrays.equals(cells, other.cells);
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(cells);
    }

    /** Representación en tres líneas, con '.' para el hueco. */
    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < CELLS; i++) {
            sb.append(cells[i] == 0 ? "." : String.valueOf(cells[i]));
            sb.append((i + 1) % SIDE == 0 ? '\n' : ' ');
        }
        return sb.toString();
    }
}
