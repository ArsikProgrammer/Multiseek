package kz.docsearch.merge;

/**
 * Прямоугольник на странице в долях от её размера.
 * Начало координат — левый верхний угол, значения в диапазоне 0..1.
 *
 * @param x горизонтальная координата левого края
 * @param y вертикальная координата верхнего края
 * @param w ширина
 * @param h высота
 */
public record BBox(double x, double y, double w, double h) {

    public BBox {
        if (!isUnit(x) || !isUnit(y) || !isUnit(w) || !isUnit(h)) {
            throw new IllegalArgumentException("Координаты должны быть в диапазоне 0..1: " + x + "," + y + "," + w + "," + h);
        }
        if (w <= 0 || h <= 0) {
            throw new IllegalArgumentException("Ширина и высота должны быть больше нуля");
        }
        if (x + w > 1.0 + 1e-9 || y + h > 1.0 + 1e-9) {
            throw new IllegalArgumentException("Прямоугольник выходит за границу страницы");
        }
    }

    private static boolean isUnit(double v) {
        return v >= 0.0 && v <= 1.0;
    }

    /** Объединяющий прямоугольник; {@code null}, если оба аргумента пусты. */
    public static BBox union(BBox a, BBox b) {
        if (a == null) {
            return b;
        }
        if (b == null) {
            return a;
        }
        double x = Math.min(a.x, b.x);
        double y = Math.min(a.y, b.y);
        double right = Math.max(a.x + a.w, b.x + b.w);
        double bottom = Math.max(a.y + a.h, b.y + b.h);
        return new BBox(x, y, right - x, bottom - y);
    }

    public double area() {
        return w * h;
    }
}
