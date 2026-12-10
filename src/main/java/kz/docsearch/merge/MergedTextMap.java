package kz.docsearch.merge;

import java.util.List;

/**
 * Итоговая карта после объединения слоёв.
 *
 * @param contentHash SHA-256 содержимого файла
 * @param language код языка или {@code null}
 * @param blocks блоки в порядке чтения
 */
public record MergedTextMap(String contentHash, String language, List<MergedBlock> blocks) {

    public MergedTextMap {
        blocks = List.copyOf(blocks);
    }
}
