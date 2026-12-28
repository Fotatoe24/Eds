import cv2
import numpy as np


class ImagePreprocessor:

    COLOR_TYPE = "Colored Low-Light Image"
    GRAYSCALE_TYPE = "Already Low-Light Grayscale Image"

    DEFAULT_OPTIONS = {
        "low_light_transformation": False,
        "convert_to_grayscale": True,
        "resize": False,
        "noise_reduction": True,
        "histogram_equalization": True
    }
    GRAYSCALE_CHANNEL_TOLERANCE = 8

    @classmethod
    def detect_image_type(cls, image_path):
        """Infer the image type from its stored pixel channels."""
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8:
            return None
        if image.ndim == 2:
            return cls.GRAYSCALE_TYPE
        if image.ndim == 3 and image.shape[2] in (3, 4):
            return (
                cls.GRAYSCALE_TYPE
                if cls._is_grayscale_image(image)
                else cls.COLOR_TYPE
            )
        return None

    @classmethod
    def _is_grayscale_image(cls, image):
        if image.ndim == 2:
            return True
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            return False
        color = image[:, :, :3].astype(np.int16)
        channel_spread = color.max(axis=2) - color.min(axis=2)
        return not np.any(channel_spread > cls.GRAYSCALE_CHANNEL_TOLERANCE)

    @classmethod
    def effective_options(cls, image_type, options=None):
        settings = {**cls.DEFAULT_OPTIONS, **(options or {})}
        if image_type in (cls.GRAYSCALE_TYPE, "Already Grayscale"):
            # The image is already grayscale, so only the conversion is skipped.
            # Blur and equalization are the same for every image.
            settings["convert_to_grayscale"] = False
            settings["low_light_transformation"] = False
        return settings

    # ======================================
    # Main Preprocessing Function
    # ======================================
    def preprocess(
        self,
        image_path,
        image_type="Colored Low-Light Image",
        options=None
    ):

        return self.preprocess_stages(image_path, image_type, options)["equalized"]

    def preprocess_stages(self, image_path, image_type=COLOR_TYPE, options=None):
        """Return independent snapshots in the framework's processing order."""
        options = self.effective_options(image_type, options)
        if image_type not in (self.COLOR_TYPE, self.GRAYSCALE_TYPE, "Already Grayscale"):
            raise ValueError(f"Unsupported image type: {image_type}")
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("Unable to load the selected image.")
        if image.dtype != np.uint8:
            raise ValueError("Please select an 8-bit image. Higher bit depths are not converted automatically.")
        original = image.copy()
        already_gray = image_type in (self.GRAYSCALE_TYPE, "Already Grayscale")
        if already_gray and image.ndim == 3:
            if not self._is_grayscale_image(image):
                raise ValueError(
                    "This image contains color. Select Colored Low-Light Image to process it."
                )
            image = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        if options["low_light_transformation"]:
            image = self.low_light_transform(image)
        if image.ndim == 2:
            gray = image.copy()
        elif options["convert_to_grayscale"]:
            gray = self.convert_to_grayscale(image)
        else:
            raise ValueError("Colored images must be converted to grayscale before edge detection.")
        resized = self.resize_image(gray) if options["resize"] else gray.copy()
        blurred = self.gaussian_blur(resized) if options["noise_reduction"] else resized.copy()
        equalized = self.histogram_equalization(blurred) if options["histogram_equalization"] else blurred.copy()
        return {"original": original, "grayscale": gray, "resized": resized,
                "blurred": blurred, "equalized": equalized, "options": options}

    # ======================================
    # Shared Steps (used by the app and the thesis evaluation)
    # ======================================
    def prepare_gray(self, gray):
        """Apply the standard blur and equalization to a grayscale array."""
        return self.histogram_equalization(self.gaussian_blur(gray))

    # ======================================
    # Resize Image
    # ======================================
    def resize_image(self, image):

        return cv2.resize(
            image,
            (512, 512),
            interpolation=cv2.INTER_AREA
        )

    # ======================================
    # Convert to Grayscale
    # ======================================
    def convert_to_grayscale(self, image):

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    # ======================================
    # Histogram Equalization
    # ======================================
    def histogram_equalization(self, image):

        return cv2.equalizeHist(image)

    # ======================================
    # Gaussian Blur
    # ======================================
    def gaussian_blur(self, image):

        return cv2.GaussianBlur(
            image,
            (5, 5),
            0
        )

    # ======================================
    # Low-Light Transformation
    # ======================================
    def low_light_transform(self, image, brightness_factor=0.5):
        """Reduce brightness to simulate a low-light capture condition."""

        return cv2.convertScaleAbs(
            image,
            alpha=brightness_factor,
            beta=0
        )
