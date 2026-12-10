package kz.docsearch.merge;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Подготовка и нормализация текста для объединения слоёв.
 *
 * <p>Подготовка убирает мягкие переносы и склейку переноса, приводит пробелы к одному.
 * Нормализация приводит слово к нижнему регистру и заменяет латинские буквы-двойники
 * кириллицей, если слово смешало две азбуки: это типичная ошибка OCR.</p>
 */
public final class TextNormalizer {

    private TextNormalizer() {
    }

    /** Готовит текст блока к поиску и сравнению. */
    public static String prepare(String raw) {
        if (raw == null || raw.isBlank()) {
            return "";
        }
        String s = Normalizer.normalize(raw, Normalizer.Form.NFKC);
        s = s.replace("\u00AD", "");
        s = s.replaceAll("(?<=\\p{L})-\\s+(?=\\p{L})", "");
        s = s.replaceAll("\\s+", " ").strip();
        return s;
    }

    /** Делит подготовленный текст на слова. */
    public static List<Token> tokens(String prepared) {
        List<Token> out = new ArrayList<>();
        int i = 0;
        int n = prepared.length();
        while (i < n) {
            int cp = prepared.codePointAt(i);
            if (!Character.isLetterOrDigit(cp)) {
                i += Character.charCount(cp);
                continue;
            }
            int start = i;
            while (i < n) {
                int inner = prepared.codePointAt(i);
                if (!Character.isLetterOrDigit(inner)) {
                    break;
                }
                i += Character.charCount(inner);
            }
            String word = prepared.substring(start, i).toLowerCase(Locale.ROOT);
            out.add(new Token(fold(word), start, i));
        }
        return out;
    }

    /**
     * Заменяет латинские двойники кириллицей, но только в слове, которое смешало азбуки.
     */
    static String fold(String word) {
        boolean hasCyrillic = word.codePoints().anyMatch(c -> c >= 0x0400 && c <= 0x04FF);
        boolean hasLatin = word.codePoints().anyMatch(c -> (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'));
        if (!hasCyrillic || !hasLatin) {
            return word;
        }
        StringBuilder sb = new StringBuilder(word.length());
        for (int i = 0; i < word.length(); i++) {
            char c = word.charAt(i);
            sb.append(switch (c) {
                case 'a' -> 'а';
                case 'e' -> 'е';
                case 'o' -> 'о';
                case 'p' -> 'р';
                case 'c' -> 'с';
                case 'x' -> 'х';
                case 'y' -> 'у';
                case 'k' -> 'к';
                case 'm' -> 'м';
                case 't' -> 'т';
                case 'h' -> 'н';
                case 'b' -> 'в';
                default -> c;
            });
        }
        return sb.toString();
    }

    /** Расстояние Левенштейна. */
    public static int levenshtein(String a, String b) {
        int n = a.length();
        int m = b.length();
        int[] prev = new int[m + 1];
        int[] cur = new int[m + 1];
        for (int j = 0; j <= m; j++) {
            prev[j] = j;
        }
        for (int i = 1; i <= n; i++) {
            cur[0] = i;
            for (int j = 1; j <= m; j++) {
                int cost = a.charAt(i - 1) == b.charAt(j - 1) ? 0 : 1;
                cur[j] = Math.min(Math.min(cur[j - 1] + 1, prev[j] + 1), prev[j - 1] + cost);
            }
            int[] tmp = prev;
            prev = cur;
            cur = tmp;
        }
        return prev[m];
    }

    /** Похожесть двух слов: 1 - расстояние / длина большей строки. */
    public static boolean similar(String a, String b, double threshold) {
        if (a.equals(b)) {
            return true;
        }
        int max = Math.max(a.length(), b.length());
        if (max == 0) {
            return true;
        }
        return 1.0 - levenshtein(a, b) / (double) max >= threshold;
    }
}
