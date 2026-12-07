#[allow(dead_code)]
#[path = "../src/error.rs"]
mod error;
#[allow(dead_code)]
#[path = "../src/message_type.rs"]
mod message_type;
#[path = "../src/read_util.rs"]
mod read_util;

use error::FormatError;
use read_util::{
    ensure_len, ensure_prefix_len, read_offset, read_offset_validated_size, read_offset_with_u8,
};

#[test]
fn bounds_checks_and_offset_widths() {
    // ensure len preserves bounds and overflow errors
    {
        let data = [0_u8; 4];

        assert_eq!(ensure_len(&data, 1, 3), Ok(()));
        assert_eq!(
            ensure_len(&data, 2, 3),
            Err(FormatError::UnexpectedEof {
                expected: 5,
                available: 4,
            })
        );
        assert_eq!(
            ensure_len(&data, usize::MAX, 1),
            Err(FormatError::UnexpectedEof {
                expected: usize::MAX,
                available: 4,
            })
        );
    }
    // ensure prefix len preserves prefix errors
    {
        let data = [0_u8; 4];

        assert_eq!(ensure_prefix_len(&data, 4), Ok(()));
        assert_eq!(
            ensure_prefix_len(&data, 5),
            Err(FormatError::UnexpectedEof {
                expected: 5,
                available: 4,
            })
        );
    }
    // read offset preserves widths and error precedence
    {
        let data = [1_u8, 2, 3, 4, 5, 6, 7, 8];

        assert_eq!(read_offset(&data, 0, 2), Ok(0x0201));
        assert_eq!(read_offset(&data, 0, 4), Ok(0x0403_0201));
        assert_eq!(read_offset(&data, 0, 8), Ok(0x0807_0605_0403_0201));
        assert_eq!(
            read_offset(&data, 0, 1),
            Err(FormatError::InvalidOffsetSize(1))
        );
        assert_eq!(
            read_offset(&[], 0, 1),
            Err(FormatError::UnexpectedEof {
                expected: 1,
                available: 0,
            })
        );
    }
    // read offset with u8 preserves one byte width
    {
        let data = [1_u8, 2, 3, 4, 5, 6, 7, 8];

        assert_eq!(read_offset_with_u8(&data, 0, 1), Ok(1));
        assert_eq!(read_offset_with_u8(&data, 0, 2), Ok(0x0201));
        assert_eq!(
            read_offset_with_u8(&data, 0, 3),
            Err(FormatError::InvalidOffsetSize(3))
        );
    }
    // read offset validated size preserves supported widths
    {
        let data = [1_u8, 2, 3, 4, 5, 6, 7, 8];

        assert_eq!(read_offset_validated_size(&data, 0, 2), Ok(0x0201));
        assert_eq!(
            read_offset_validated_size(&data, 0, 8),
            Ok(0x0807_0605_0403_0201)
        );
    }
}
