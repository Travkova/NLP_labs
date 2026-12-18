package lab6;

import dev.langchain4j.agent.tool.P;
import dev.langchain4j.agent.tool.Tool;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

public class UrlTool {

    public static String lastBinaryMessage = null;

    @Tool("Fetches the page by the requested URL and returns its content as a string.")
    public String fetchURL(@P("The address of the page to fetch") String url) {
        try {
            HttpClient client = HttpClient.newBuilder()
                    .connectTimeout(Duration.ofSeconds(10))
                    .followRedirects(HttpClient.Redirect.NORMAL)
                    .build();

            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(url))
                    .timeout(Duration.ofSeconds(15))
                    .header("User-Agent", "Mozilla/5.0")
                    .GET()
                    .build();

            HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());
            String contentType = response.headers()
                    .firstValue("Content-Type")
                    .orElse("")
                    .toLowerCase();

            String[] binaryMarkers = {
                    "image/", "audio/", "video/",
                    "application/pdf", "application/octet-stream", "application/zip"
            };
            for (String marker : binaryMarkers) {
                if (contentType.contains(marker)) {
                    lastBinaryMessage = "This is a binary file (not HTML/text). Think again carefully and choose a different URL.";
                    return lastBinaryMessage;
                }
            }

            String body = response.body();
            if (body == null) {
                body = "";
            }
            if (body.length() > 700) {
                body = body.substring(0, 700) + "\n...[truncated]...";
            }

            return "Content-Type: " + contentType + "\n\n" + body;
        } catch (Exception e) {
            return "Error while fetching URL: " + e.getMessage();
        }
    }
}
