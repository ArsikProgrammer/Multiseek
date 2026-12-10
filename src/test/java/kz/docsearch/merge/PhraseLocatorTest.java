package kz.docsearch.merge;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

import java.util.List;
import org.junit.jupiter.api.Test;

class PhraseLocatorTest {

    private static final BBox TOP = new BBox(0.10, 0.10, 0.80, 0.10);
    private static final BBox MIDDLE = new BBox(0.10, 0.20, 0.80, 0.10);
    private static final BBox NEXT_PAGE = new BBox(0.10, 0.05, 0.80, 0.10);

    private final PhraseLocator locator = new PhraseLocator();

    private static Block ocr(String id, int page, int order, String value, BBox box) {
        return new Block(id, Layer.OCR, page, order, value, box, null, null, 0.9);
    }

    private static MergedTextMap map(Block... blocks) {
        return new TextMapMerger().merge(null, new TextMap("hash", "ru", List.of(blocks)));
    }

    @Test
    void фраза_на_границе_двух_блоков_находится() {
        MergedTextMap map = map(
                ocr("b1", 1, 1, "поставка осуществляется", TOP),
                ocr("b2", 1, 2, "в течение 30 дней", MIDDLE));

        List<PhraseLocator.PhraseHit> hits = locator.find(map, "осуществляется в течение");

        assertEquals(1, hits.size());
        PhraseLocator.PhraseHit hit = hits.get(0);
        assertEquals(1, hit.page());
        assertEquals(2, hit.spans().size());
        assertEquals("b1", hit.spans().get(0).blockId());
        assertEquals("b2", hit.spans().get(1).blockId());
        assertNotNull(hit.bbox());
        assertEquals("осуществляется в течение", hit.text());
    }

    @Test
    void фраза_на_границе_страниц_находится() {
        MergedTextMap map = map(
                ocr("b1", 1, 1, "в течение 30 дней", MIDDLE),
                ocr("b2", 2, 1, "Поставка оборудования снова", NEXT_PAGE));

        List<PhraseLocator.PhraseHit> hits = locator.find(map, "30 дней Поставка");

        assertEquals(1, hits.size());
        assertEquals(1, hits.get(0).page());
        assertEquals(2, hits.get(0).spans().size());
        assertEquals(2, hits.get(0).spans().get(1).page());
        assertEquals("30 дней Поставка", hits.get(0).text());
    }

    @Test
    void позиции_слов_указывают_на_текст_блока() {
        MergedTextMap map = map(ocr("b1", 1, 1, "Договор поставки оборудования", TOP));

        PhraseLocator.PhraseHit hit = locator.find(map, "поставки").get(0);
        PhraseLocator.Span span = hit.spans().get(0);
        String blockText = map.blocks().get(0).text();

        assertEquals("поставки", blockText.substring(span.start(), span.end()));
    }

    @Test
    void поиск_без_совпадений_даёт_пустой_список() {
        MergedTextMap map = map(ocr("b1", 1, 1, "Договор поставки", TOP));

        assertEquals(0, locator.find(map, "аренда").size());
        assertEquals(0, locator.find(map, "  ").size());
    }
}
