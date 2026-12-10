package kz.docsearch.merge;

import java.util.List;

/**
 * Итоговая карта текста одного содержимого на одном языке.
 *
 * @param contentHash SHA-256 содержимого файла
 * @param language код языка (ru, kk, en) или {@code null}, пока язык не определён
 * @param blocks блоки карты
 */
public record TextMap(String contentHash, String language, List<Block> blocks) {

    public TextMap {
        blocks = List.copyOf(blocks);
    }
}
