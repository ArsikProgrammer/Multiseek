package kz.docsearch.merge;

/**
 * Блок карты текста: не больше абзаца вместе с положением на странице.
 *
 * @param blockId устойчивый идентификатор блока внутри карты
 * @param layer слой, из которого получен блок
 * @param page номер страницы, начиная с 1
 * @param order порядок блока внутри слоя на странице, начиная с 1
 * @param text текст блока в исходном виде
 * @param bbox координаты блока в долях страницы; {@code null} — координат нет
 * @param row номер строки таблицы; {@code null} — блок не из таблицы
 * @param col номер столбца таблицы; {@code null} — блок не из таблицы
 * @param confidence уверенность распознавания 0..1
 */
public record Block(
        String blockId,
        Layer layer,
        int page,
        int order,
        String text,
        BBox bbox,
        Integer row,
        Integer col,
        double confidence) {

    public Block {
        if (blockId == null || blockId.isBlank()) {
            throw new IllegalArgumentException("blockId обязателен");
        }
        if (page < 1) {
            throw new IllegalArgumentException("page начинается с 1");
        }
        if (text == null) {
            throw new IllegalArgumentException("text обязателен");
        }
    }
}
