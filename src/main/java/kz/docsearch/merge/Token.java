package kz.docsearch.merge;

/**
 * Слово после нормализации.
 *
 * @param norm нормализованная форма для сравнения
 * @param start начало в подготовленном тексте блока
 * @param end конец в подготовленном тексте блока
 */
public record Token(String norm, int start, int end) {
}
