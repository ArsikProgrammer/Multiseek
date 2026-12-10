package kz.docsearch.merge;

/**
 * Блок итоговой карты: текст из текстового слоя, страница и координаты из слоя распознавания.
 *
 * @param blockId идентификатор блока
 * @param page номер страницы, начиная с 1
 * @param order порядок чтения внутри страницы, начиная с 1
 * @param text текст блока
 * @param bbox координаты; {@code null} — точных координат нет, блок остаётся доступным для поиска
 * @param row номер строки таблицы или {@code null}
 * @param col номер столбца таблицы или {@code null}
 * @param confidence уверенность распознавания 0..1
 * @param exactCoordinates признак наличия точных координат
 */
public record MergedBlock(
        String blockId,
        int page,
        int order,
        String text,
        BBox bbox,
        Integer row,
        Integer col,
        double confidence,
        boolean exactCoordinates) {
}
