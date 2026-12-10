package kz.docsearch.merge;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Ищет фразу в итоговой карте, в том числе на границе блоков, страниц и частей документа.
 */
public final class PhraseLocator {

    /**
     * Находит все вхождения фразы.
     *
     * @param map итоговая карта
     * @param phrase фраза в любом регистре
     * @return вхождения в порядке чтения
     */
    public List<PhraseHit> find(MergedTextMap map, String phrase) {
        List<String> wanted = TextNormalizer.tokens(TextNormalizer.prepare(phrase)).stream()
                .map(Token::norm)
                .toList();
        if (wanted.isEmpty()) {
            return List.of();
        }
        List<MergedBlock> blocks = new ArrayList<>(map.blocks());
        blocks.sort(Comparator.comparingInt(MergedBlock::page).thenComparingInt(MergedBlock::order));

        List<Slot> stream = new ArrayList<>();
        for (MergedBlock block : blocks) {
            String prepared = TextNormalizer.prepare(block.text());
            for (Token token : TextNormalizer.tokens(prepared)) {
                stream.add(new Slot(block, prepared, token));
            }
        }

        List<PhraseHit> hits = new ArrayList<>();
        for (int i = 0; i + wanted.size() <= stream.size(); i++) {
            boolean matched = true;
            for (int k = 0; k < wanted.size(); k++) {
                if (!stream.get(i + k).token().norm().equals(wanted.get(k))) {
                    matched = false;
                    break;
                }
            }
            if (matched) {
                hits.add(hit(stream.subList(i, i + wanted.size())));
            }
        }
        return hits;
    }

    private PhraseHit hit(List<Slot> slots) {
        List<Span> spans = new ArrayList<>();
        BBox box = null;
        StringBuilder text = new StringBuilder();
        Slot first = slots.get(0);
        MergedBlock current = first.block();
        int start = first.token().start();
        int end = first.token().end();
        for (int i = 1; i <= slots.size(); i++) {
            boolean boundary = i == slots.size() || !slots.get(i).block().blockId().equals(current.blockId());
            if (boundary) {
                spans.add(new Span(current.blockId(), current.page(), start, end, current.bbox()));
                box = BBox.union(box, current.bbox());
                if (!text.isEmpty()) {
                    text.append(' ');
                }
                text.append(current.text(), start, end);
                if (i < slots.size()) {
                    current = slots.get(i).block();
                    start = slots.get(i).token().start();
                    end = slots.get(i).token().end();
                }
            } else {
                end = slots.get(i).token().end();
            }
        }
        return new PhraseHit(first.block().page(), spans, box, text.toString());
    }

    /** Часть вхождения внутри одного блока. */
    public record Span(String blockId, int page, int start, int end, BBox bbox) {
    }

    /** Вхождение фразы: один или несколько смежных блоков. */
    public record PhraseHit(int page, List<Span> spans, BBox bbox, String text) {

        public PhraseHit {
            spans = List.copyOf(spans);
        }
    }

    private record Slot(MergedBlock block, String prepared, Token token) {
    }
}
