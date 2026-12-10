package kz.docsearch.merge;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Объединяет текстовый слой и слой распознавания в итоговую карту текста.
 *
 * <p>Текст берётся из текстового слоя: он точный. Страница, координаты и табличные
 * адреса берутся из слоя распознавания. Блок текстового слоя без надёжного
 * соответствия остаётся в карте без координат.</p>
 *
 * <p>Алгоритм детерминированный: тот же вход даёт тот же результат побитово.
 * Порядок поступления слоёв не важен — результат зависит только от их содержимого.</p>
 */
public final class TextMapMerger {

    /** Минимальная доля общих слов, при которой блоки считаются соответствием. */
    private static final double MIN_BLOCK_SIMILARITY = 0.5;

    /** Порог похожести слов с учётом ошибок OCR. */
    private static final double TOKEN_SIMILARITY = 0.8;

    /** Предел ячеек динамического программирования для одного блока. */
    private static final int MAX_ALIGN_CELLS = 4_000_000;

    /**
     * Строит итоговую карту.
     *
     * @param textLayer текстовый слой или {@code null} для изображений
     * @param ocrLayer слой распознавания или {@code null}, если его нет
     * @return итоговая карта
     */
    public MergedTextMap merge(TextMap textLayer, TextMap ocrLayer) {
        if (textLayer == null && ocrLayer == null) {
            throw new IllegalArgumentException("Нужен хотя бы один слой");
        }
        if (textLayer == null) {
            return fromOcr(ocrLayer);
        }
        if (ocrLayer == null || ocrLayer.blocks().isEmpty()) {
            return fromText(textLayer);
        }
        List<Block> textBlocks = dedupe(textLayer.blocks());
        if (textBlocks.isEmpty()) {
            return fromOcr(ocrLayer);
        }

        Map<Integer, List<Block>> ocrByPage = new TreeMap<>();
        for (Block block : dedupe(ocrLayer.blocks())) {
            if (!TextNormalizer.prepare(block.text()).isEmpty()) {
                ocrByPage.computeIfAbsent(block.page(), page -> new ArrayList<>()).add(block);
            }
        }
        Map<Integer, List<Block>> textByPage = new TreeMap<>();
        for (Block block : textBlocks) {
            textByPage.computeIfAbsent(block.page(), page -> new ArrayList<>()).add(block);
        }

        List<MergedBlock> blocks = new ArrayList<>();
        for (Map.Entry<Integer, List<Block>> entry : textByPage.entrySet()) {
            blocks.addAll(mergePage(entry.getKey(), entry.getValue(),
                    ocrByPage.getOrDefault(entry.getKey(), List.of())));
        }
        blocks.sort(Comparator.comparingInt(MergedBlock::page).thenComparingInt(MergedBlock::order));

        String language = textLayer.language() != null ? textLayer.language() : ocrLayer.language();
        String hash = textLayer.contentHash() != null ? textLayer.contentHash() : ocrLayer.contentHash();
        return new MergedTextMap(hash, language, blocks);
    }

    private List<MergedBlock> mergePage(int page, List<Block> textBlocks, List<Block> ocrBlocks) {
        List<Draft> drafts = new ArrayList<>(textBlocks.size());
        double previousKey = -1.0;
        for (Block textBlock : textBlocks) {
            String text = TextNormalizer.prepare(textBlock.text());
            Block match = bestMatch(text, ocrBlocks);
            double key = previousKey + 0.5;
            MergedBlock merged = new MergedBlock(textBlock.blockId(), page, 0, text,
                    null, null, null, 0.0, false);
            if (match != null && match.bbox() != null) {
                Alignment alignment = align(text, TextNormalizer.prepare(match.text()));
                if (alignment.share() >= MIN_BLOCK_SIMILARITY) {
                    key = match.order() * 1_000_000.0 + alignment.firstOcrIndex();
                    merged = new MergedBlock(textBlock.blockId(), page, 0, text,
                            match.bbox(), match.row(), match.col(), match.confidence(), true);
                }
            }
            previousKey = key;
            drafts.add(new Draft(merged, key));
        }
        drafts.sort(Comparator.comparingDouble(Draft::key));

        List<MergedBlock> out = new ArrayList<>(drafts.size());
        int order = 0;
        for (Draft draft : drafts) {
            MergedBlock block = draft.block();
            out.add(new MergedBlock(block.blockId(), block.page(), ++order, block.text(), block.bbox(),
                    block.row(), block.col(), block.confidence(), block.exactCoordinates()));
        }
        return out;
    }

    private Block bestMatch(String text, List<Block> ocrBlocks) {
        List<String> source = norms(text);
        if (source.isEmpty()) {
            return null;
        }
        Block best = null;
        double bestScore = 0.0;
        for (Block candidate : ocrBlocks) {
            double score = overlap(source, norms(TextNormalizer.prepare(candidate.text())));
            if (score > bestScore) {
                bestScore = score;
                best = candidate;
            }
        }
        return bestScore >= MIN_BLOCK_SIMILARITY ? best : null;
    }

    private List<String> norms(String prepared) {
        return TextNormalizer.tokens(prepared).stream().map(Token::norm).toList();
    }

    private double overlap(List<String> a, List<String> b) {
        if (a.isEmpty() || b.isEmpty()) {
            return 0.0;
        }
        boolean[] used = new boolean[b.size()];
        int common = 0;
        for (String word : a) {
            for (int j = 0; j < b.size(); j++) {
                if (!used[j] && TextNormalizer.similar(word, b.get(j), TOKEN_SIMILARITY)) {
                    used[j] = true;
                    common++;
                    break;
                }
            }
        }
        return common / (double) Math.max(a.size(), b.size());
    }

    private Alignment align(String text, String ocrText) {
        List<Token> a = TextNormalizer.tokens(text);
        List<Token> b = TextNormalizer.tokens(ocrText);
        if (a.isEmpty()) {
            return new Alignment(0, 0, 0);
        }
        if (b.isEmpty()) {
            return new Alignment(0, a.size(), 0);
        }
        if ((long) a.size() * b.size() > MAX_ALIGN_CELLS) {
            int matched = 0;
            int j = 0;
            for (Token left : a) {
                for (int k = j; k < b.size(); k++) {
                    if (TextNormalizer.similar(left.norm(), b.get(k).norm(), TOKEN_SIMILARITY)) {
                        matched++;
                        j = k + 1;
                        break;
                    }
                }
            }
            return new Alignment(matched, a.size(), 0);
        }

        int n = a.size();
        int m = b.size();
        int[][] dp = new int[n + 1][m + 1];
        for (int i = 1; i <= n; i++) {
            for (int j = 1; j <= m; j++) {
                if (TextNormalizer.similar(a.get(i - 1).norm(), b.get(j - 1).norm(), TOKEN_SIMILARITY)) {
                    dp[i][j] = dp[i - 1][j - 1] + 1;
                } else {
                    dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1]);
                }
            }
        }
        int i = n;
        int j = m;
        int matched = 0;
        int firstOcr = -1;
        while (i > 0 && j > 0) {
            if (TextNormalizer.similar(a.get(i - 1).norm(), b.get(j - 1).norm(), TOKEN_SIMILARITY)
                    && dp[i][j] == dp[i - 1][j - 1] + 1) {
                matched++;
                firstOcr = j - 1;
                i--;
                j--;
            } else if (dp[i - 1][j] >= dp[i][j - 1]) {
                i--;
            } else {
                j--;
            }
        }
        return new Alignment(matched, n, Math.max(firstOcr, 0));
    }

    private MergedTextMap fromText(TextMap textLayer) {
        List<MergedBlock> blocks = new ArrayList<>();
        Map<Integer, Integer> counters = new TreeMap<>();
        for (Block block : dedupe(textLayer.blocks())) {
            int order = counters.merge(block.page(), 1, Integer::sum);
            blocks.add(new MergedBlock(block.blockId(), block.page(), order,
                    TextNormalizer.prepare(block.text()), null, block.row(), block.col(),
                    block.confidence(), false));
        }
        blocks.sort(Comparator.comparingInt(MergedBlock::page).thenComparingInt(MergedBlock::order));
        return new MergedTextMap(textLayer.contentHash(), textLayer.language(), blocks);
    }

    private MergedTextMap fromOcr(TextMap ocrLayer) {
        List<MergedBlock> blocks = new ArrayList<>();
        for (Block block : dedupe(ocrLayer.blocks())) {
            String text = TextNormalizer.prepare(block.text());
            if (text.isEmpty()) {
                continue;
            }
            blocks.add(new MergedBlock(block.blockId(), block.page(), block.order(), text,
                    block.bbox(), block.row(), block.col(), block.confidence(), block.bbox() != null));
        }
        blocks.sort(Comparator.comparingInt(MergedBlock::page).thenComparingInt(MergedBlock::order));
        return new MergedTextMap(ocrLayer.contentHash(), ocrLayer.language(), blocks);
    }

    private List<Block> dedupe(List<Block> blocks) {
        Map<String, Block> byId = new LinkedHashMap<>();
        for (Block block : blocks) {
            byId.putIfAbsent(block.blockId(), block);
        }
        return List.copyOf(byId.values());
    }

    private record Draft(MergedBlock block, double key) {
    }

    private record Alignment(int matched, int textTokens, int firstOcrIndex) {
        double share() {
            return textTokens == 0 ? 0.0 : matched / (double) textTokens;
        }
    }
}
