//! Safe-ish wrappers over the raw `gl` bindings.
//!
//! Trimmed from upstream `gls` to only the functions the EdgeFirst HAL uses.

// The texture-image wrappers mirror the GL entry points' arity by design.
#![allow(clippy::too_many_arguments)]

use crate::{gl, Error, GLchar, GLeglImageOES, GLenum, GLint, GLsizei, GLuint};
use std::ffi::CStr;

/// Select active texture unit.
pub fn active_texture(texture: GLenum) {
    unsafe { gl::ActiveTexture(texture) }
}

/// Bind a named texture to a texturing target.
pub fn bind_texture(target: GLenum, texture: GLuint) {
    unsafe { gl::BindTexture(target, texture) }
}

/// Specify pixel arithmetic for RGB and alpha components separately.
pub fn blend_func_separate(
    sfactor_rgb: GLenum,
    dfactor_rgb: GLenum,
    sfactor_alpha: GLenum,
    dfactor_alpha: GLenum,
) {
    unsafe { gl::BlendFuncSeparate(sfactor_rgb, dfactor_rgb, sfactor_alpha, dfactor_alpha) }
}

/// Disable a server-side GL capability.
pub fn disable(cap: GLenum) {
    unsafe { gl::Disable(cap) }
}

/// Define a 2D texture image from an `EGLImage` (zero-copy import).
// `image` is an opaque EGL handle passed straight to the driver; keeping this a
// safe wrapper matches upstream `gls` and the HAL's call sites.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn egl_image_target_texture_2d_oes(target: GLenum, image: GLeglImageOES) {
    unsafe { gl::EGLImageTargetTexture2DOES(target, image) }
}

/// Enable a server-side GL capability.
pub fn enable(cap: GLenum) {
    unsafe { gl::Enable(cap) }
}

/// Block until all GL execution is complete.
pub fn finish() {
    unsafe { gl::Finish() }
}

/// Return a string describing the current GL connection.
///
/// # Errors
///
/// The GL error when `glGetString` returns null, or `GL_OUT_OF_MEMORY` when
/// the copy of the string cannot be allocated.
pub fn get_string(name: GLenum) -> Result<String, Error> {
    unsafe {
        let name: *const GLchar = gl::GetString(name) as *const GLchar;
        if name.is_null() {
            Err(Error::new())
        } else {
            owned_string(CStr::from_ptr(name))
        }
    }
}

/// Byte length of the GL string `name`; `0` when GL returns none.
pub fn get_string_bytes(name: GLenum) -> usize {
    unsafe {
        let name: *const GLchar = gl::GetString(name) as *const GLchar;
        if name.is_null() {
            0
        } else {
            CStr::from_ptr(name).to_bytes().len()
        }
    }
}

/// `text` as an owned `String`, each invalid UTF-8 sequence replaced by
/// U+FFFD; `GL_OUT_OF_MEMORY` when the copy cannot be allocated.
fn owned_string(text: &CStr) -> Result<String, Error> {
    const REPLACEMENT: &str = "\u{fffd}";
    let chunks = || text.to_bytes().utf8_chunks();
    let len = chunks().fold(0usize, |len, chunk| {
        let replaced = if chunk.invalid().is_empty() {
            0
        } else {
            REPLACEMENT.len()
        };
        len.saturating_add(chunk.valid().len())
            .saturating_add(replaced)
    });
    let mut owned = String::new();
    owned
        .try_reserve_exact(len)
        .map_err(|_| Error::out_of_memory())?;
    for chunk in chunks() {
        owned.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            owned.push_str(REPLACEMENT);
        }
    }
    Ok(owned)
}

/// Specify a two-dimensional texture image.
pub fn tex_image2d<T>(
    target: GLenum,
    level: GLint,
    internalformat: GLint,
    width: GLsizei,
    height: GLsizei,
    border: GLint,
    format: GLenum,
    type_: GLenum,
    pixels: Option<&[T]>,
) where
    T: Sized,
{
    let ptr = match pixels {
        Some(v) => v.as_ptr() as *const core::ffi::c_void,
        None => std::ptr::null(),
    };
    unsafe {
        gl::TexImage2D(
            target,
            level,
            internalformat,
            width,
            height,
            border,
            format,
            type_,
            ptr,
        );
    }
}

/// Specify a three-dimensional texture image.
pub fn tex_image3d<T>(
    target: GLenum,
    level: GLint,
    internalformat: GLint,
    width: GLsizei,
    height: GLsizei,
    depth: GLsizei,
    border: GLint,
    format: GLenum,
    type_: GLenum,
    pixels: Option<&[T]>,
) where
    T: Sized,
{
    let ptr = match pixels {
        Some(v) => v.as_ptr() as *const core::ffi::c_void,
        None => std::ptr::null(),
    };
    unsafe {
        gl::TexImage3D(
            target,
            level,
            internalformat,
            width,
            height,
            depth,
            border,
            format,
            type_,
            ptr,
        );
    }
}

/// Set an integer texture parameter.
pub fn tex_parameteri(target: GLenum, pname: GLenum, param: GLint) {
    unsafe {
        gl::TexParameteri(target, pname, param);
    }
}

/// Install a program object as part of current rendering state.
pub fn use_program(program: GLuint) {
    unsafe {
        gl::UseProgram(program);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_string_copies_and_replaces_invalid_utf8() {
        assert_eq!(owned_string(c"OpenGL ES 3.1").unwrap(), "OpenGL ES 3.1");
        assert_eq!(owned_string(c"a\xffb").unwrap(), "a\u{fffd}b");
        assert_eq!(owned_string(c"").unwrap(), "");
    }

    #[test]
    fn owned_string_replaces_like_to_string_lossy() {
        for text in [
            c"\xf0\x9f\x98x\xff\xfe end",
            c"\xe2\x82",
            c"ok \xc3\xa9 \xed\xa0\x80",
        ] {
            let owned = owned_string(text).unwrap();
            assert_eq!(owned, text.to_string_lossy());
            assert_eq!(owned.capacity(), owned.len());
        }
    }

    #[test]
    fn out_of_memory_is_the_gl_error() {
        assert_eq!(
            Error::out_of_memory().to_str(),
            "There is not enough memory left to execute the command"
        );
    }
}
