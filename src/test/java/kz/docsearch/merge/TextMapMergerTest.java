package kz.docsearch.merge;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

class TextMapMergerTest {

    private static final BBox FIRST_QUARTER = new BBox(0.05, 0.10, 0.40, 0.20);
    private static final BBox SECOND_QUARTER = new BBox(0.55, 0.10, 0.40, 0.20);

    private final TextMapMerger merger = new TextMapMerger();

    private static Block text(String id, int page, int order, String value) {
        return new Block(id, Layer.TEXT, page, order, value, null, null, null, 1.0);
    }

    private static Block ocr(String id, int page, int order, String value, BBox box) {
        return new Block(id, Layer.OCR, page, order, value, box, null, null, 0.92);
    }

    private static TextMap map(String hash, String language, Block... blocks) {
        return new TextMap(hash, language, List.of(blocks));
    }

    @Test
    void совпадение_даёт_координаты_и_текст_из_текстового_слоя() {
        TextMap textLayer = map("hash", "ru", text("t1", 1, 1, "Договор поставки оборудования"));
        TextMap ocrLayer = map("hash", "ru", ocr("o1", 1, 1, "Договор поставки оборудования", FIRST_QUARTER));

        MergedTextMap merged = merger.merge(textLayer, ocrLayer);

        assertEquals(1, merged.blocks().size());
        MergedBlock block = merged.blocks().get(0);
        assertTrue(block.exactCoordinates());
        assertEquals(FIRST_QUARTER, block.bbox());
        assertEquals("Договор поставки оборудования", block.text());
        assertEquals("ru", merged.language());
    }

    @Test
    void латинские_двойники_в_распознанном_тексте_не_ломают_соответствие() {
        TextMap textLayer = map("hash", "ru", text("t1", 1, 1, "Договор поставки оборудования"));
        TextMap ocrLayer = map("hash", "ru",
                ocr("o1", 1, 1, "Дoгoвор пoставки oбoрудования", FIRST_QUARTER));

        MergedTextMap merged = merger.merge(textLayer, ocrLayer);

        assertTrue(merged.blocks().get(0).exactCoordinates());
        assertEquals(FIRST_QUARTER, merged.blocks().get(0).bbox());
    }

    @Test
    void перенос_слова_склеивается() {
        TextMap textLayer = map("hash", "ru", text("t1", 1, 1, "инфор-\nматика"));
        TextMap ocrLayer = map("hash", "ru", ocr("o1", 1, 1, "информатика", FIRST_QUARTER));

        MergedTextMap merged = merger.merge(textLayer, ocrLayer);

        assertEquals("информатика", merged.blocks().get(0).text());
        assertEquals(FIRST_QUARTER, merged.blocks().get(0).bbox());
    }

    @Test
    void блок_без_соответствия_остаётся_без_координат() {
        TextMap textLayer = map("hash", "ru",
                text("t1", 1, 1, "Основной текст страницы"),
                text("t2", 2, 1, "Страница 7"));
        TextMap ocrLayer = map("hash", "ru",
                ocr("o1", 1, 1, "Основной текст страницы", FIRST_QUARTER));

        MergedTextMap merged = merger.merge(textLayer, ocrLayer);

        assertEquals(2, merged.blocks().size());
        MergedBlock footer = merged.blocks().stream()
                .filter(b -> b.blockId().equals("t2"))
                .findFirst()
                .orElseThrow();
        assertFalse(footer.exactCoordinates());
        assertNull(footer.bbox());
        assertEquals("Страница 7", footer.text());
    }

    @Test
    void колонтитул_без_координат_находится_поиском() {
        TextMap textLayer = map("hash", "ru", text("t1", 2, 1, "Страница 7"));
        MergedTextMap merged = merger.merge(textLayer, null);

        PhraseLocator.PhraseHit hit = new PhraseLocator().find(merged, "Страница 7").get(0);

        assertEquals("t1", hit.spans().get(0).blockId());
        assertNull(hit.bbox());
    }

    @Test
    void две_колонки_получают_свои_координаты_при_обратном_порядке_распознавания() {
        TextMap textLayer = map("hash", "ru",
                text("tl", 1, 1, "Левая колонка текст"),
                text("tr", 1, 2, "Правая колонка текст"));
        TextMap ocrLayer = map("hash", "ru",
                ocr("or", 1, 1, "Правая колонка текст", SECOND_QUARTER),
                ocr("ol", 1, 2, "Левая колонка текст", FIRST_QUARTER));

        MergedTextMap merged = merger.merge(textLayer, ocrLayer);

        MergedBlock left = merged.blocks().stream().filter(b -> b.blockId().equals("tl")).findFirst().orElseThrow();
        MergedBlock right = merged.blocks().stream().filter(b -> b.blockId().equals("tr")).findFirst().orElseThrow();
        assertEquals(FIRST_QUARTER, left.bbox());
        assertEquals(SECOND_QUARTER, right.bbox());
    }

    @Test
    void адрес_ячейки_таблицы_переносится_из_слоя_распознавания() {
        TextMap textLayer = map("hash", "ru", text("t1", 1, 1, "Итого 1000 тенге"));
        TextMap ocrLayer = map("hash", "ru", new Block("o1", Layer.OCR, 1, 1,
                "Итого 1000 тенге", FIRST_QUARTER, 3, 2, 0.9));

        MergedBlock block = merger.merge(textLayer, ocrLayer).blocks().get(0);

        assertEquals(3, block.row());
        assertEquals(2, block.col());
    }

    @Test
    void повторная_доставка_и_повторный_расчёт_не_дают_дубликатов() {
        TextMap textLayer = map("hash", "ru",
                text("t1", 1, 1, "Договор поставки"),
                text("t1", 1, 1, "Договор поставки"));
        TextMap ocrLayer = map("hash", "ru", ocr("o1", 1, 1, "Договор поставки", FIRST_QUARTER));

        MergedTextMap first = merger.merge(textLayer, ocrLayer);
        MergedTextMap second = merger.merge(textLayer, ocrLayer);

        assertEquals(1, first.blocks().size());
        assertEquals(first.blocks(), second.blocks());
    }

    @Test
    void изображение_без_текстового_слоя_даёт_карту_из_распознавания() {
        TextMap ocrLayer = map("hash", "kk",
                ocr("o1", 1, 1, "Мәтін бірінші жол", FIRST_QUARTER),
                ocr("o2", 1, 2, "Мәтін екінші жол", SECOND_QUARTER));

        MergedTextMap merged = merger.merge(null, ocrLayer);

        assertEquals(2, merged.blocks().size());
        assertEquals("kk", merged.language());
        assertTrue(merged.blocks().get(0).exactCoordinates());
        assertEquals(1, merged.blocks().get(0).order());
        assertEquals(2, merged.blocks().get(1).order());
    }

    @Test
    void шум_распознавания_не_добавляет_текстовых_блоков() {
        TextMap textLayer = map("hash", "ru", text("t1", 1, 1, "Основной текст"));
        TextMap ocrLayer = map("hash", "ru",
                ocr("o1", 1, 1, "Основной текст", FIRST_QUARTER),
                ocr("noise", 1, 2, "###", new BBox(0.9, 0.9, 0.05, 0.05)));

        MergedTextMap merged = merger.merge(textLayer, ocrLayer);

        assertEquals(1, merged.blocks().size());
        assertEquals("Основной текст", merged.blocks().get(0).text());
    }
}
