//! Terminal support for ANSI escape sequences
//!
//! Reference: tblite/src/tblite/context/terminal.f90

/// Terminal color code for ANSI escape sequences
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Color {
    /// Style descriptor (0-8)
    pub style: i8,
    /// Foreground color descriptor (0-7)
    pub fg: i8,
    /// Background color descriptor (0-7)
    pub bg: i8,
}

impl Color {
    /// Check if any color or style is active
    pub fn is_active(&self) -> bool {
        self.fg >= 0 || self.bg >= 0 || self.style > 0
    }
}

/// Style constants
pub const RESET: Color = Color {
    style: 0,
    fg: -1,
    bg: -1,
};
pub const BOLD: Color = Color {
    style: 1,
    fg: -1,
    bg: -1,
};
pub const DIM: Color = Color {
    style: 2,
    fg: -1,
    bg: -1,
};
pub const ITALIC: Color = Color {
    style: 3,
    fg: -1,
    bg: -1,
};
pub const UNDERLINE: Color = Color {
    style: 4,
    fg: -1,
    bg: -1,
};
pub const BLINK: Color = Color {
    style: 5,
    fg: -1,
    bg: -1,
};
pub const REVERSE: Color = Color {
    style: 7,
    fg: -1,
    bg: -1,
};
pub const HIDDEN: Color = Color {
    style: 8,
    fg: -1,
    bg: -1,
};

/// Foreground color constants
pub const BLACK: Color = Color {
    style: -1,
    fg: 0,
    bg: -1,
};
pub const RED: Color = Color {
    style: -1,
    fg: 1,
    bg: -1,
};
pub const GREEN: Color = Color {
    style: -1,
    fg: 2,
    bg: -1,
};
pub const YELLOW: Color = Color {
    style: -1,
    fg: 3,
    bg: -1,
};
pub const BLUE: Color = Color {
    style: -1,
    fg: 4,
    bg: -1,
};
pub const MAGENTA: Color = Color {
    style: -1,
    fg: 5,
    bg: -1,
};
pub const CYAN: Color = Color {
    style: -1,
    fg: 6,
    bg: -1,
};
pub const WHITE: Color = Color {
    style: -1,
    fg: 7,
    bg: -1,
};

/// Background color constants
pub const BG_BLACK: Color = Color {
    style: -1,
    fg: -1,
    bg: 0,
};
pub const BG_RED: Color = Color {
    style: -1,
    fg: -1,
    bg: 1,
};
pub const BG_GREEN: Color = Color {
    style: -1,
    fg: -1,
    bg: 2,
};
pub const BG_YELLOW: Color = Color {
    style: -1,
    fg: -1,
    bg: 3,
};
pub const BG_BLUE: Color = Color {
    style: -1,
    fg: -1,
    bg: 4,
};
pub const BG_MAGENTA: Color = Color {
    style: -1,
    fg: -1,
    bg: 5,
};
pub const BG_CYAN: Color = Color {
    style: -1,
    fg: -1,
    bg: 6,
};
pub const BG_WHITE: Color = Color {
    style: -1,
    fg: -1,
    bg: 7,
};

/// Add two escape sequences (right value overrides left)
impl std::ops::Add for Color {
    type Output = Color;

    fn add(self, rhs: Color) -> Color {
        Color {
            style: if rhs.style >= 0 {
                rhs.style
            } else {
                self.style
            },
            fg: if rhs.fg >= 0 { rhs.fg } else { self.fg },
            bg: if rhs.bg >= 0 { rhs.bg } else { self.bg },
        }
    }
}

/// Transform a color code into an actual ANSI escape sequence
pub fn escape(code: Color) -> String {
    if code.is_active() {
        let mut result = String::from("\x1b[0");
        if code.style >= 0 && code.style < 10 {
            result.push_str(&format!(";{}", code.style));
        }
        if code.fg >= 0 && code.fg < 10 {
            result.push_str(&format!(";3{}", code.fg));
        }
        if code.bg >= 0 && code.bg < 10 {
            result.push_str(&format!(";4{}", code.bg));
        }
        result.push('m');
        result
    } else {
        String::new()
    }
}

/// Terminal colorizer for handling colorful output
#[derive(Debug, Clone)]
pub struct Terminal {
    /// Reset style
    pub reset: Color,
    /// Bold style
    pub bold: Color,
    /// Dim style
    pub dim: Color,
    /// Italic style
    pub italic: Color,
    /// Underline style
    pub underline: Color,
    /// Blink style
    pub blink: Color,
    /// Reverse style
    pub reverse: Color,
    /// Hidden style
    pub hidden: Color,

    /// Black foreground
    pub black: Color,
    /// Red foreground
    pub red: Color,
    /// Green foreground
    pub green: Color,
    /// Yellow foreground
    pub yellow: Color,
    /// Blue foreground
    pub blue: Color,
    /// Magenta foreground
    pub magenta: Color,
    /// Cyan foreground
    pub cyan: Color,
    /// White foreground
    pub white: Color,

    /// Black background
    pub bg_black: Color,
    /// Red background
    pub bg_red: Color,
    /// Green background
    pub bg_green: Color,
    /// Yellow background
    pub bg_yellow: Color,
    /// Blue background
    pub bg_blue: Color,
    /// Magenta background
    pub bg_magenta: Color,
    /// Cyan background
    pub bg_cyan: Color,
    /// White background
    pub bg_white: Color,

    /// Bold black
    pub bold_black: Color,
    /// Bold red
    pub bold_red: Color,
    /// Bold green
    pub bold_green: Color,
    /// Bold yellow
    pub bold_yellow: Color,
    /// Bold blue
    pub bold_blue: Color,
    /// Bold magenta
    pub bold_magenta: Color,
    /// Bold cyan
    pub bold_cyan: Color,
    /// Bold white
    pub bold_white: Color,

    /// Whether to use colors
    use_color: bool,
}

impl Default for Terminal {
    fn default() -> Self {
        Self::new(false)
    }
}

impl Terminal {
    /// Create a new terminal colorizer
    pub fn new(use_color: bool) -> Self {
        if use_color {
            Terminal {
                reset: RESET,
                bold: BOLD,
                dim: DIM,
                italic: ITALIC,
                underline: UNDERLINE,
                blink: BLINK,
                reverse: REVERSE,
                hidden: HIDDEN,
                black: BLACK,
                red: RED,
                green: GREEN,
                yellow: YELLOW,
                blue: BLUE,
                magenta: MAGENTA,
                cyan: CYAN,
                white: WHITE,
                bg_black: BG_BLACK,
                bg_red: BG_RED,
                bg_green: BG_GREEN,
                bg_yellow: BG_YELLOW,
                bg_blue: BG_BLUE,
                bg_magenta: BG_MAGENTA,
                bg_cyan: BG_CYAN,
                bg_white: BG_WHITE,
                bold_black: BOLD + BLACK,
                bold_red: BOLD + RED,
                bold_green: BOLD + GREEN,
                bold_yellow: BOLD + YELLOW,
                bold_blue: BOLD + BLUE,
                bold_magenta: BOLD + MAGENTA,
                bold_cyan: BOLD + CYAN,
                bold_white: BOLD + WHITE,
                use_color: true,
            }
        } else {
            Terminal {
                reset: Color::default(),
                bold: Color::default(),
                dim: Color::default(),
                italic: Color::default(),
                underline: Color::default(),
                blink: Color::default(),
                reverse: Color::default(),
                hidden: Color::default(),
                black: Color::default(),
                red: Color::default(),
                green: Color::default(),
                yellow: Color::default(),
                blue: Color::default(),
                magenta: Color::default(),
                cyan: Color::default(),
                white: Color::default(),
                bg_black: Color::default(),
                bg_red: Color::default(),
                bg_green: Color::default(),
                bg_yellow: Color::default(),
                bg_blue: Color::default(),
                bg_magenta: Color::default(),
                bg_cyan: Color::default(),
                bg_white: Color::default(),
                bold_black: Color::default(),
                bold_red: Color::default(),
                bold_green: Color::default(),
                bold_yellow: Color::default(),
                bold_blue: Color::default(),
                bold_magenta: Color::default(),
                bold_cyan: Color::default(),
                bold_white: Color::default(),
                use_color: false,
            }
        }
    }

    /// Check if color output is enabled
    pub fn is_color_enabled(&self) -> bool {
        self.use_color
    }
}

/// Colorize a string with a given color
pub fn colorize(text: &str, color: Color) -> String {
    if color.is_active() {
        format!("{}{}{}", escape(color), text, escape(RESET))
    } else {
        text.to_string()
    }
}

/// Write a separator line
pub fn write_separator(width: usize, style: Color) {
    let sep = "─".repeat(width);
    println!("{}{}{}", escape(style), sep, escape(RESET));
}

/// Write a clear line (move cursor to beginning and clear)
pub fn terminal_clear() {
    print!("\x1b[2J");
    print!("\x1b[H");
}

/// Move cursor up n lines
pub fn terminal_mark(lines: usize) {
    print!("\x1b[{}A", lines);
}

/// Terminal configuration
#[derive(Debug, Clone)]
pub struct TerminalConfig {
    /// Enable color output
    pub color: bool,
    /// Enable Unicode characters
    pub unicode: bool,
    /// Terminal width
    pub width: usize,
}

impl Default for TerminalConfig {
    fn default() -> Self {
        Self {
            color: true,
            unicode: true,
            width: 80,
        }
    }
}

impl Default for Color {
    fn default() -> Self {
        Self {
            style: -1,
            fg: -1,
            bg: -1,
        }
    }
}

impl TerminalConfig {
    /// Create a new terminal configuration
    pub fn new() -> Self {
        Self::default()
    }

    /// Set color enabled
    pub fn with_color(mut self, color: bool) -> Self {
        self.color = color;
        self
    }

    /// Set unicode enabled
    pub fn with_unicode(mut self, unicode: bool) -> Self {
        self.unicode = unicode;
        self
    }

    /// Set terminal width
    pub fn with_width(mut self, width: usize) -> Self {
        self.width = width;
        self
    }

    /// Build a Terminal from this configuration
    pub fn build(&self) -> Terminal {
        Terminal::new(self.color)
    }
}

/// Update terminal settings
pub fn terminal_update(
    config: &mut TerminalConfig,
    color: Option<bool>,
    unicode: Option<bool>,
    width: Option<usize>,
) {
    if let Some(c) = color {
        config.color = c;
    }
    if let Some(u) = unicode {
        config.unicode = u;
    }
    if let Some(w) = width {
        config.width = w;
    }
}

/// Create a new terminal from configuration
pub fn terminal_create(config: &TerminalConfig) -> Terminal {
    config.build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_color_default() {
        let color = Color::default();
        assert!(!color.is_active());
    }

    #[test]
    fn test_color_add() {
        let combined = BOLD + RED;
        assert_eq!(combined.style, 1);
        assert_eq!(combined.fg, 1);
        assert_eq!(combined.bg, -1);
    }

    #[test]
    fn test_escape_empty() {
        let code = Color::default();
        assert_eq!(escape(code), "");
    }

    #[test]
    fn test_escape_bold() {
        let code = BOLD;
        let esc = escape(code);
        assert!(esc.contains("1"));
    }

    #[test]
    fn test_terminal_no_color() {
        let term = Terminal::new(false);
        assert!(!term.is_color_enabled());
        // Colors should be inactive when color is disabled
        assert!(!term.red.is_active());
    }

    #[test]
    fn test_terminal_with_color() {
        let term = Terminal::new(true);
        assert!(term.is_color_enabled());
        assert!(term.red.is_active());
    }

    #[test]
    fn test_colorize() {
        let result = colorize("hello", RED);
        assert!(result.contains("hello"));
        assert!(result.contains("\x1b["));
    }

    #[test]
    fn test_colorize_inactive() {
        let color = Color::default();
        let result = colorize("hello", color);
        assert_eq!(result, "hello");
    }

    #[test]
    fn test_terminal_config_default() {
        let config = TerminalConfig::default();
        assert!(config.color);
        assert!(config.unicode);
        assert_eq!(config.width, 80);
    }

    #[test]
    fn test_terminal_config_builder() {
        let config = TerminalConfig::new()
            .with_color(false)
            .with_unicode(false)
            .with_width(120);
        assert!(!config.color);
        assert!(!config.unicode);
        assert_eq!(config.width, 120);
    }

    #[test]
    fn test_terminal_update() {
        let mut config = TerminalConfig::default();
        terminal_update(&mut config, Some(false), None, Some(100));
        assert!(!config.color);
        assert_eq!(config.width, 100);
    }

    #[test]
    fn test_write_separator() {
        write_separator(40, CYAN);
    }

    #[test]
    fn test_color_constants() {
        assert_eq!(BOLD.style, 1);
        assert_eq!(RED.fg, 1);
        assert_eq!(BG_BLUE.bg, 4);
    }
}
