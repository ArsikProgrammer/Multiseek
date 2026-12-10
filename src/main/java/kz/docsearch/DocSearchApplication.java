package kz.docsearch;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/** Точка входа сервиса поиска. */
@SpringBootApplication
public class DocSearchApplication {

    public static void main(String[] args) {
        SpringApplication.run(DocSearchApplication.class, args);
    }
}
