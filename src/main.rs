use std::env;
use std::io;
use std::sync::mpsc;
use std::time::Duration;

use crossterm::ExecutableCommand;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures::StreamExt;
use ratatui::Frame;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use serde::Deserialize;

// ── DeepSeek streaming response structures ──

#[derive(Deserialize, Debug)]
struct Delta {
    content: Option<String>,
}

#[derive(Deserialize, Debug)]
struct Choice {
    delta: Delta,
}

#[derive(Deserialize, Debug)]
struct Chunk {
    choices: Vec<Choice>,
}

// ── Application state ──

struct Message {
    role: String,
    content: String,
}

enum UiEvent {
    Token(String),
    Done,
    Error(String),
}

struct App {
    messages: Vec<Message>,
    input: String,
    loading: bool,
    scroll: u16,
}

impl App {
    fn new() -> Self {
        Self {
            messages: vec![],
            input: String::new(),
            loading: false,
            scroll: 0,
        }
    }

    fn add_message(&mut self, role: &str, content: String) {
        self.messages.push(Message {
            role: role.into(),
            content,
        });
    }

    fn append_to_last(&mut self, token: &str) {
        if let Some(last) = self.messages.last_mut() {
            last.content.push_str(token);
        }
    }

    fn scroll_up(&mut self, lines: u16) {
        self.scroll = self.scroll.saturating_sub(lines);
    }

    fn scroll_down(&mut self, lines: u16) {
        self.scroll = self.scroll.saturating_add(lines);
    }
}

// ── DeepSeek streaming API call ──

async fn stream_chat(
    client: &reqwest::Client,
    api_key: &str,
    api_messages: Vec<serde_json::Value>,
    tx: mpsc::Sender<UiEvent>,
) {
    let body = serde_json::json!({
        "model": "deepseek-v4-pro",
        "messages": api_messages,
        "stream": true
    });

    let response = match client
        .post("https://api.deepseek.com/chat/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(UiEvent::Error(format!("Request failed: {e}")));
            return;
        }
    };

    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        let _ = tx.send(UiEvent::Error(format!("HTTP {status}: {text}")));
        return;
    }

    let mut stream = response.bytes_stream();
    let mut buf = String::new();

    while let Some(item) = stream.next().await {
        let bytes = match item {
            Ok(b) => b,
            Err(e) => {
                let _ = tx.send(UiEvent::Error(format!("Stream error: {e}")));
                return;
            }
        };
        buf.push_str(&String::from_utf8_lossy(&bytes));

        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim().to_owned();
            buf.drain(..=nl);

            if line.is_empty() {
                continue;
            }

            if line == "data: [DONE]" {
                let _ = tx.send(UiEvent::Done);
                return;
            }

            if let Some(data) = line.strip_prefix("data: ") {
                if let Ok(chunk) = serde_json::from_str::<Chunk>(data) {
                    for choice in &chunk.choices {
                        if let Some(ref content) = choice.delta.content {
                            if !content.is_empty() {
                                let _ = tx.send(UiEvent::Token(content.clone()));
                            }
                        }
                    }
                }
            }
        }
    }

    let _ = tx.send(UiEvent::Done);
}

// ── Rendering ──

fn ui(frame: &mut Frame, app: &App) {
    let area = frame.area();

    let layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(1), Constraint::Length(3)])
        .split(area);

    // ── Chat messages ──
    let mut lines: Vec<Line> = Vec::new();
    for msg in &app.messages {
        let (label, color) = match msg.role.as_str() {
            "user" => ("You: ", Color::Cyan),
            _ => ("AI: ", Color::Green),
        };
        lines.push(Line::from(vec![
            Span::styled(label, Style::default().fg(color)),
            Span::raw(&msg.content),
        ]));
    }
    if lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "Type a message and press Enter to start.",
            Style::default().fg(Color::DarkGray),
        )));
    }

    let chat = Paragraph::new(Text::from(lines))
        .block(Block::default().borders(Borders::ALL).title(" Chat "))
        .wrap(Wrap { trim: false })
        .scroll((app.scroll, 0));

    frame.render_widget(chat, layout[0]);

    // ── Input bar ──
    let status = if app.loading { " [thinking...]" } else { "" };
    let title = format!(" Input{status} ");
    let display = format!("> {}", app.input);
    let input = Paragraph::new(display).block(Block::default().borders(Borders::ALL).title(title));

    frame.render_widget(input, layout[1]);

    // Set cursor at end of input
    frame.set_cursor_position((
        (layout[1].x + 3 + app.input.len() as u16).min(layout[1].right()),
        layout[1].y + 1,
    ));
}

// ── Entry point ──

fn main() -> anyhow::Result<()> {
    let api_key =
        env::var("DEEPSEEK_API_KEY").expect("DEEPSEEK_API_KEY environment variable not set");

    // Terminal setup
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    stdout.execute(EnterAlternateScreen)?;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let rt = tokio::runtime::Runtime::new()?;
    let client = reqwest::Client::new();

    let mut app = App::new();
    let (tx, rx) = mpsc::channel::<UiEvent>();

    let mut running = true;

    while running {
        terminal.draw(|f| ui(f, &app))?;

        // Drain UI events from the streaming task (non-blocking)
        while let Ok(event) = rx.try_recv() {
            match event {
                UiEvent::Token(t) => app.append_to_last(&t),
                UiEvent::Done => app.loading = false,
                UiEvent::Error(e) => {
                    // Show error in the current assistant bubble
                    if app
                        .messages
                        .last()
                        .map_or(false, |m| m.role == "assistant" && m.content.is_empty())
                    {
                        app.append_to_last(&format!("[Error: {e}]"));
                    } else {
                        app.add_message("assistant", format!("[Error: {e}]"));
                    }
                    app.loading = false;
                }
            }
        }

        // Poll for keyboard input (100 ms timeout so we can redraw regularly)
        if !event::poll(Duration::from_millis(100))? {
            continue;
        }

        match event::read()? {
            Event::Key(key) if key.kind != KeyEventKind::Release => match key.code {
                KeyCode::Char(c) => app.input.push(c),
                KeyCode::Backspace => {
                    app.input.pop();
                }
                KeyCode::Enter => {
                    let text = app.input.trim().to_string();
                    app.input.clear();

                    if text.is_empty() || app.loading {
                        continue;
                    }

                    app.add_message("user", text.clone());
                    app.add_message("assistant", String::new());
                    app.loading = true;

                    // Build API messages: system prompt + all complete messages
                    let mut api_messages = vec![
                        serde_json::json!({"role": "system", "content": "You are a helpful assistant."}),
                    ];
                    // Exclude the last (empty assistant) message being streamed
                    for msg in &app.messages[..app.messages.len() - 1] {
                        api_messages.push(serde_json::json!({
                            "role": msg.role,
                            "content": msg.content
                        }));
                    }

                    let tx = tx.clone();
                    let client = client.clone();
                    let api_key = api_key.clone();

                    rt.spawn(async move {
                        stream_chat(&client, &api_key, api_messages, tx).await;
                    });
                }
                KeyCode::Up => app.scroll_up(3),
                KeyCode::Down => app.scroll_down(3),
                KeyCode::PageUp => app.scroll_up(10),
                KeyCode::PageDown => app.scroll_down(10),
                KeyCode::Esc => running = false,
                _ => {}
            },
            Event::Key(_) => {} // Release events ignored
            _ => {}
        }
    }

    // Cleanup
    disable_raw_mode()?;
    terminal.backend_mut().execute(LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(())
}
